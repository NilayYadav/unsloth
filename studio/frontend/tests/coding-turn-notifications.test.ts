// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import test, { mock } from "node:test";

import type { ChatActivity } from "../src/features/coding/coding-sidebar/activity.ts";

register("./helpers/notification-resolver.mjs", import.meta.url);

const created: string[] = [];
let hidden = true;
const define = (name: string, value: unknown) =>
  Object.defineProperty(globalThis, name, { value, configurable: true });
define("localStorage", { getItem: () => null, setItem() {}, removeItem() {} });
define("window", {
  location: { protocol: "http:" },
  localStorage,
  addEventListener() {},
  Notification: Object.assign(
    function (title: string, { body }: { body: string }) {
      created.push(`${title}: ${body}`);
      return { close() {} };
    },
    { permission: "granted" },
  ),
});
define("document", {
  get visibilityState() {
    return hidden ? "hidden" : "visible";
  },
  hasFocus: () => !hidden,
});
mock.timers.enable({ apis: ["setTimeout"] });

const { notifyTurns } = await import(
  "../src/features/coding/coding-sidebar/turn-notifications.ts"
);
const { useChatPreferencesStore } = await import(
  "../src/features/chat/stores/chat-preferences-store.ts"
);

const idle: ChatActivity = {
  waits: [],
  running: false,
  doing: null,
  subagents: [],
  model: null,
  turnEndedAt: null,
  updatedAt: null,
};
const running = { ...idle, running: true };
const waiting: ChatActivity = {
  ...running,
  waits: [{ kind: "approval", from: "main", requestId: "r" }],
};

function sent(...states: Record<string, ChatActivity>[]) {
  created.length = 0;
  for (const [index, after] of states.entries()) {
    if (index > 0) notifyTurns(states[index - 1], after, (id: string) => `Chat ${id}`);
  }
  mock.timers.tick(3_000);
  return [...created];
}

test("a Code chat that stops working or needs an answer notifies in the background", () => {
  useChatPreferencesStore.setState({ notifyWhenReplyFinishes: true });
  hidden = true;
  assert.deepEqual(sent({ a: running }, { a: idle }), ["Reply finished: Chat a"]);
  assert.deepEqual(sent({ a: running }, { a: waiting }, { a: waiting }), [
    "Code is waiting for you: Chat a",
  ]);
  assert.deepEqual(sent({ a: running, b: running }, { a: idle, b: idle }), [
    "Reply finished: Chat a",
    "Reply finished: Chat b",
  ]);
});

test("a chat that goes on working within the settle window stays quiet", () => {
  assert.deepEqual(sent({ a: running }, { a: idle }, { a: running }), []);
  assert.deepEqual(sent({ a: running }, { a: waiting }, { a: running }), []);
  assert.deepEqual(sent({ a: running, b: idle }, { a: idle, b: running }), [
    "Reply finished: Chat a",
  ]);
});

test("idle chats, a new connection, the open window and the setting stay quiet", () => {
  assert.deepEqual(sent({ a: idle }, { a: { ...idle, updatedAt: 1 } }), []);
  assert.deepEqual(sent({}, { a: idle, b: waiting }), []);
  hidden = false;
  assert.deepEqual(sent({ a: running }, { a: idle }), []);
  hidden = true;
  useChatPreferencesStore.setState({ notifyWhenReplyFinishes: false });
  assert.deepEqual(sent({ a: running }, { a: idle }), []);
});
