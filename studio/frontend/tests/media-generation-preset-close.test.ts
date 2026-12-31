// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import { createContainer } from "./helpers/small-dom.ts";
import * as React from "react";
import { createRoot } from "react-dom/client";
import type * as Hook from "../src/features/generation-presets/use-media-generation-presets.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const initial = { steps: 9, negativePrompt: "" };
const edited = { steps: 17, negativePrompt: "blur, watermarks" };
type Params = typeof initial;

function studio(t: TestContext, kind: "image" | "video", save?: () => Promise<void>) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const events = new EventTarget();
  Object.assign(window, {
    setTimeout,
    clearTimeout,
    addEventListener: events.addEventListener.bind(events),
    removeEventListener: events.removeEventListener.bind(events),
  });
  const writes: { params: Params; keepalive: boolean }[] = [];
  const { useMediaGenerationPresets } = loadWithStubs<typeof Hook>(
    new URL("../src/features/generation-presets/use-media-generation-presets.ts", import.meta.url),
    {
      react: React,
      "@/lib/toast": { toast: { error() {} } },
      "./api": {
        getMediaGenerationPresetSettings: async () => ({ saved: false }),
        saveMediaGenerationPresetSettings: async (_kind: string, state: { currentParams: Params }, keepalive = false) => {
          if (!keepalive) await save?.();
          writes.push({ params: state.currentParams, keepalive });
          return { saved: true };
        },
      },
    },
    { relativePassthrough: true },
  );
  function Form({ params }: { params: Params }) {
    useMediaGenerationPresets({
      kind,
      defaultParams: initial,
      currentParams: params,
      applyParams: (p) => p,
    });
    return null;
  }
  async function tab() {
    const root = createRoot(createContainer() as unknown as HTMLElement);
    const show = (params: Params) => React.act(async () => root.render(React.createElement(Form, { params })));
    await show(initial);
    const close = () => React.act(async () => root.unmount());
    t.after(async () => { await close(); });
    return { show, close };
  }
  return {
    tab,
    writes,
    autosave: () => React.act(async () => t.mock.timers.tick(400)),
    leave: () => React.act(async () => { events.dispatchEvent(new Event("beforeunload")); }),
  };
}

for (const kind of ["image", "video"] as const) {
  test(`${kind}: closing a settled tab leaves a newer tab's settings alone`, async (t) => {
    const { tab, writes, leave, autosave } = studio(t, kind);
    await tab();
    const editor = await tab();
    await autosave();
    assert.equal(writes.length, 2);
    await editor.show(edited);
    await autosave();
    await editor.close();
    await leave();
    assert.equal(writes.at(-1)?.params, edited);
    assert.equal(writes.length, 3);
  });
}

test("an older save finishing does not clear a newer edit waiting for its timer", async (t) => {
  let finish!: () => void;
  const pending = new Promise<void>((resolve) => { finish = resolve; });
  const { tab, writes, leave, autosave } = studio(t, "image", () => pending);
  const editor = await tab();
  await autosave();
  await editor.show(edited);
  await React.act(async () => finish());
  assert.deepEqual(writes, [{ params: initial, keepalive: false }]);
  await leave();
  assert.deepEqual(writes.at(-1), { params: edited, keepalive: true });
});

test("unmount retries a failed autosave with keepalive", async (t) => {
  const { tab, writes, autosave } = studio(t, "video", async () => { throw new Error("offline"); });
  const editor = await tab();
  await editor.show(edited);
  await autosave();
  assert.equal(writes.length, 0);
  await editor.close();
  assert.deepEqual(writes, [{ params: edited, keepalive: true }]);
});
