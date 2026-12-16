// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import { loadTelegram } from "./telegram-api";
import { type TelegramStatus, telegramPollDelay } from "./telegram-state";

export type Perform = (request: () => Promise<TelegramStatus>) => Promise<boolean>;

export function useTelegramChannel(active: boolean) {
  const [status, setStatus] = useState<TelegramStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const epoch = useRef(0);

  // biome-ignore lint/correctness/useExhaustiveDependencies: revision restarts polling after a change
  useEffect(() => {
    if (!active) return;
    let stopped = false;
    let timer: number | null = null;
    const poll = () => {
      const seen = epoch.current;
      loadTelegram()
        .then((next) => {
          if (!stopped && seen === epoch.current) setStatus(next);
          return next;
        })
        .catch(() => null)
        .then((next) => {
          if (!stopped) timer = window.setTimeout(poll, telegramPollDelay(next));
        });
    };
    poll();
    return () => {
      stopped = true;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [active, revision]);

  const perform = useCallback<Perform>(async (request) => {
    epoch.current += 1;
    setBusy(true);
    setFailure(null);
    try {
      setStatus(await request());
      return true;
    } catch (error) {
      setFailure(error instanceof Error ? error.message : String(error));
      return false;
    } finally {
      setBusy(false);
      setRevision((value) => value + 1);
    }
  }, []);

  return { status, busy, failure, setFailure, perform };
}

export type TelegramChannel = ReturnType<typeof useTelegramChannel>;
