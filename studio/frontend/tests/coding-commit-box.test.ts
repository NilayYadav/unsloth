// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import * as commitActions from "../src/features/coding/commit-actions.ts";
import type * as BoxModule from "../src/features/coding/commit-box.tsx";
import { type Element, jsxRuntime, open, react } from "./helpers/component-view.ts";
import { loadWithStubs } from "./helpers/module-stubs.ts";

const { CommitBox } = loadWithStubs<typeof BoxModule>(
  new URL("../src/features/coding/commit-box.tsx", import.meta.url),
  {
    react,
    "react/jsx-runtime": jsxRuntime,
    "@/components/ui/dropdown-menu": {
      DropdownMenu: "DropdownMenu",
      DropdownMenuContent: "DropdownMenuContent",
      DropdownMenuItem: "DropdownMenuItem",
      DropdownMenuTrigger: "DropdownMenuTrigger",
    },
    "@/features/settings": { isMacPlatform: () => false },
    "@/lib/utils": { cn: (...parts: unknown[]) => parts.filter(Boolean).join(" ") },
    "lucide-react": new Proxy({}, { get: (_, name) => String(name) }),
    "./commit-actions": commitActions,
    "./ui": { IconButton: "IconButton" },
  },
);

globalThis.requestAnimationFrame ??= () => 0;

const changes = { commit: true, amend: false, push: true, pull_request: true };
const text = (node: unknown): string =>
  Array.isArray(node)
    ? node.map(text).join("")
    : typeof node === "string"
      ? node
      : node && typeof node === "object"
        ? text((node as Element).props?.children)
        : "";

async function commitAndOpenPr(pullRequest: object, after: object) {
  let can: object = changes;
  let branch = "feature";
  const calls: string[] = [];
  const step = (name: string, reply: object = {}) => async () => {
    calls.push(name);
    return { ok: true, ...reply };
  };
  const api = {
    commit: step("commit"),
    push: step("push"),
    amend: step("amend"),
    pullRequest: step("pull_request", pullRequest),
  };
  const view = open(CommitBox as never, () => ({
    api,
    can,
    branch,
    first: "commit_pull_request",
    writeFromDiff: null,
    comparison: "uncommitted",
    onDone: () => {
      can = after;
    },
  }));
  const submit = async () => {
    view.find("form")[0].props.onSubmit({ preventDefault() {} });
    await view.settle();
    await view.settle();
  };
  await view.settle();
  view.find("input")[0].props.onChange({ target: { value: "Add a feature" } });
  await view.settle();
  await submit();
  const checkout = async (name: string, next: object) => {
    branch = name;
    can = next;
    await view.settle();
  };
  return { view, calls, submit, checkout };
}

test("the pull request link stays after there is nothing left to commit", async () => {
  const { view, calls } = await commitAndOpenPr(
    { url: "https://example.test/pr/1" },
    { ...changes, commit: false, open_pull_request: true },
  );
  assert.deepEqual(calls, ["commit", "push", "pull_request"]);
  assert.equal(view.find("a", { href: "https://example.test/pr/1" }).length, 1);
  assert.equal(view.find("form").length, 0, "nothing offers the same pull request again");
});

test("a result never hides what the checkout needs now", async () => {
  const clean = { ...changes, commit: false, open_pull_request: true };
  const { view, checkout } = await commitAndOpenPr({ url: "https://example.test/pr/1" }, clean);
  await checkout("feature", { ...changes, commit: false, push: false, pull_request: false, blocked: "Resolve the conflicted files before committing." });
  assert.ok(view.find("p").map(text).includes("Resolve the conflicted files before committing."));
  await checkout("another", clean);
  assert.equal(view.find("a").length, 0, "the link belongs to the other branch");
  assert.equal(view.find("form").length, 1, "this branch can open its own pull request");
});

test("a failed pull request says why and can be opened again without a new commit", async () => {
  const { view, calls, submit } = await commitAndOpenPr(
    { ok: false, code: "pull_request_failed", message: "please run: gh auth login" },
    { ...changes, commit: false, open_pull_request: true },
  );
  assert.equal(text(view.find("p", { role: "alert" })[0]), "please run: gh auth login");
  assert.equal(view.find("input")[0].props.value, "Add a feature");
  await submit();
  assert.deepEqual(calls.slice(3), ["push", "pull_request"]);
});

test("changes that cannot be committed say why", async () => {
  const view = open(CommitBox as never, () => ({
    api: {},
    can: { ...changes, commit: false, push: false, pull_request: false, blocked: "Resolve the conflicted files before committing." },
    branch: "feature",
    first: null,
    writeFromDiff: null,
    comparison: "uncommitted",
    onDone() {},
  }));
  await view.settle();
  assert.equal(text(view.find("p")[0]), "Resolve the conflicted files before committing.");
});
