// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { telegramMatches } from "../src/features/connectors/connector-model.ts";
import {
  TELEGRAM_TONE,
  isTelegramBotToken,
  normalizeTelegramStatus,
  telegramPollDelay,
} from "../src/features/connectors/telegram-state.ts";

const FAKE_TOKEN = `123456789:${"A".repeat(35)}`;

test("a bot token must look like the one @BotFather hands out", () => {
  assert.equal(isTelegramBotToken(FAKE_TOKEN), true);
  assert.equal(isTelegramBotToken(`  ${FAKE_TOKEN}\n`), true);
  assert.equal(isTelegramBotToken("123456789"), false);
  assert.equal(isTelegramBotToken(`abc:${"A".repeat(35)}`), false);
  assert.equal(isTelegramBotToken(`123456789:${"A".repeat(10)}`), false);
});

test("the status reads the API shape and falls back on unknown values", () => {
  const status = normalizeTelegramStatus({
    configured: true,
    enabled: true,
    // biome-ignore lint/style/useNamingConvention: API schema
    allow_tools: true,
    state: "running",
    username: "studio_bot",
    users: [{ id: "42", name: "@owner" }, { id: "7" }],
    // biome-ignore lint/style/useNamingConvention: API schema
    pending: [{ code: "a1b2c3", name: "@guest", expires_at: 99 }],
  });
  assert.deepEqual(status, {
    configured: true,
    enabled: true,
    allowTools: true,
    state: "running",
    username: "studio_bot",
    error: null,
    users: [
      { id: "42", name: "@owner" },
      { id: "7", name: "7" },
    ],
    pending: [{ code: "a1b2c3", name: "@guest", expiresAt: 99 }],
  });
  const odd = normalizeTelegramStatus({
    configured: false,
    enabled: false,
    // biome-ignore lint/style/useNamingConvention: API schema
    allow_tools: false,
    state: "exploded",
  });
  assert.equal(odd.state, "error");
  assert.deepEqual([odd.users, odd.pending], [[], []]);
});

test("polling speeds up while a pairing code waits", () => {
  const base = normalizeTelegramStatus({
    configured: true,
    enabled: true,
    // biome-ignore lint/style/useNamingConvention: API schema
    allow_tools: false,
    state: "running",
  });
  const waiting = { ...base, pending: [{ code: "x", name: "", expiresAt: 1 }] };
  assert.ok(telegramPollDelay(waiting) < telegramPollDelay(base));
  assert.ok(telegramPollDelay(null) >= telegramPollDelay(base));
});

test("the Connectors search finds Telegram by name, bot and chat", () => {
  const description = "Chat with Unsloth from Telegram through your own bot.";
  for (const query of ["", "telegram", "Bot", "chat", "telegram bot"]) {
    assert.equal(telegramMatches(description, query), true, query);
  }
  assert.equal(telegramMatches(description, "slack"), false);
  assert.equal(telegramMatches("Чат с ботом", "telegram"), true);
});

test("only a working bot reads as connected", () => {
  assert.deepEqual(
    Object.entries(TELEGRAM_TONE).filter(([, tone]) => tone === "ok").map(([state]) => state),
    ["running"],
  );
  assert.equal(TELEGRAM_TONE.unauthorized, "error");
  assert.equal(TELEGRAM_TONE.conflict, "warn");
});
