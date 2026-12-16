// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type TelegramState =
  | "off"
  | "starting"
  | "running"
  | "conflict"
  | "unauthorized"
  | "error";

export type TelegramUser = { id: string; name: string };
export type TelegramPairing = { code: string; name: string; expiresAt: number };

export type TelegramStatus = {
  configured: boolean;
  enabled: boolean;
  allowTools: boolean;
  state: TelegramState;
  username: string | null;
  error: string | null;
  users: TelegramUser[];
  pending: TelegramPairing[];
};

export type ApiTelegramStatus = {
  configured: boolean;
  enabled: boolean;
  // biome-ignore lint/style/useNamingConvention: API schema
  allow_tools: boolean;
  state: string;
  username?: string | null;
  error?: string | null;
  users?: { id: string; name?: string | null }[];
  // biome-ignore lint/style/useNamingConvention: API schema
  pending?: { code: string; name?: string | null; expires_at: number }[];
};

const STATES: readonly TelegramState[] = [
  "off",
  "starting",
  "running",
  "conflict",
  "unauthorized",
  "error",
];

export const TELEGRAM_TONE: Record<TelegramState, "ok" | "warn" | "error" | "muted"> = {
  off: "muted",
  starting: "muted",
  running: "ok",
  conflict: "warn",
  unauthorized: "error",
  error: "error",
};

export const BOT_FATHER_URL = "https://t.me/BotFather";

const BOT_TOKEN_RE = /^\d{5,}:[A-Za-z0-9_-]{30,}$/;

export function isTelegramBotToken(value: string): boolean {
  return BOT_TOKEN_RE.test(value.trim());
}

export function normalizeTelegramStatus(
  raw: ApiTelegramStatus,
): TelegramStatus {
  return {
    configured: raw.configured === true,
    enabled: raw.enabled === true,
    allowTools: raw.allow_tools === true,
    state: STATES.includes(raw.state as TelegramState)
      ? (raw.state as TelegramState)
      : "error",
    username: raw.username || null,
    error: raw.error || null,
    users: (raw.users ?? []).map((user) => ({
      id: user.id,
      name: user.name || user.id,
    })),
    pending: (raw.pending ?? []).map((entry) => ({
      code: entry.code,
      name: entry.name || "",
      expiresAt: entry.expires_at,
    })),
  };
}

// Quicker while a pairing code waits, so it shows up soon after the message.
export function telegramPollDelay(status: TelegramStatus | null): number {
  if (!status?.enabled) {
    return 10_000;
  }
  return status.state === "starting" || status.pending.length > 0
    ? 2_000
    : 4_000;
}
