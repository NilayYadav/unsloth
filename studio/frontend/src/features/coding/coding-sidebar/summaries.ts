// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { codingRequest } from "../api";
import { consumeCodingEvents } from "../events";
import { codingSession } from "../shared-session";
import { type Activities, applySummaryEvent } from "./activity";
import { listedTitle } from "./model";
import { notifyTurns } from "./turn-notifications";

/** What every chat this Mimir process has open is doing, by conversation ID. */
export const useChatSummaries = create<{ activity: Activities }>(() => ({
  activity: {},
}));

function chatTitle(id: string) {
  const { conversations, provisionalTitles } = codingSession.getSnapshot();
  const chat = conversations.find((listed) => listed.id === id);
  return chat ? listedTitle(chat, provisionalTitles) : "Untitled chat";
}

const pause = (ms: number, signal: AbortSignal) =>
  new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });

/** One stream for the whole list; while it is down no status is claimed. */
export async function watchChatSummaries(signal: AbortSignal) {
  const publish = (activity: Activities) =>
    useChatSummaries.setState({ activity });
  let delay = 1000;
  while (!signal.aborted) {
    try {
      const response = await codingRequest("/summaries", {
        signal,
        headers: { Accept: "text/event-stream" },
      });
      if (response.body)
        await consumeCodingEvents(response.body, signal, (view) => {
          delay = 1000;
          const before = useChatSummaries.getState().activity;
          const after = applySummaryEvent(
            before,
            (view as { event?: unknown } | null)?.event,
          );
          publish(after);
          notifyTurns(before, after, chatTitle);
        });
    } catch {
      // Reconnects below; a stopped Code runtime refuses until it is restarted.
    }
    publish({});
    if (signal.aborted) return;
    await pause(delay, signal);
    delay = Math.min(delay * 2, 30_000);
  }
}
