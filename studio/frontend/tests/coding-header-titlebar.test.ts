// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { readSrc } from "./helpers/kit.ts";

test("Code's header controls stay above the macOS titlebar drag strip", () => {
  const page = readSrc("features/coding/coding-page.tsx");
  const start = page.indexOf("<header");
  const header = page.slice(start, page.indexOf("</header>", start));
  assert.match(header, /"@container pointer-events-none relative z-40 flex h-12 /);
  assert.match(header, /<h2\s+className="pointer-events-auto flex /);
  const controls = header.indexOf('<div className="pointer-events-auto ml-auto flex ');
  assert.ok(controls > 0);
  for (const control of ["<CodingContextUsage", "<CodingSummary", "ref={setSettingsTriggerHost}", "<CodingPanelToggle"])
    assert.ok(header.indexOf(control) > controls, control);
});
