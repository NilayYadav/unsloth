// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { type TelegramStatus, normalizeTelegramStatus } from "./telegram-state";

export type { TelegramStatus } from "./telegram-state";

async function requestTelegram(
  path = "",
  init?: RequestInit,
): Promise<TelegramStatus> {
  const response = await authFetch(`/api/telegram${path}`, init);
  if (!response.ok) {
    throw new Error(
      await readFastApiError(response, "Telegram request failed"),
    );
  }
  return normalizeTelegramStatus(await response.json());
}

function json(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export const loadTelegram = () => requestTelegram();
export const updateTelegram = (patch: {
  token?: string;
  enabled?: boolean;
  allowTools?: boolean;
}) =>
  requestTelegram(
    "",
    json("PUT", {
      ...(patch.token === undefined
        ? {}
        : {
            token: patch.token,
            timezone: Intl.DateTimeFormat().resolvedOptions().timeZone,
          }),
      ...(patch.enabled === undefined ? {} : { enabled: patch.enabled }),
      ...(patch.allowTools === undefined
        ? {}
        : // biome-ignore lint/style/useNamingConvention: API schema
          { allow_tools: patch.allowTools }),
    }),
  );
export const removeTelegramToken = () =>
  requestTelegram("/token", { method: "DELETE" });
export const decideTelegramPairing = (code: string, approve: boolean) =>
  requestTelegram(
    `/pairings/${encodeURIComponent(code)}`,
    json("POST", { approve }),
  );
export const removeTelegramUser = (id: string) =>
  requestTelegram(`/users/${encodeURIComponent(id)}`, { method: "DELETE" });
