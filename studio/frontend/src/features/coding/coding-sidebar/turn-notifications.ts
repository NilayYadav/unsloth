// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  cancelBackgroundNotification,
  notifyInBackground,
} from "@/features/chat/utils/reply-finished-notification";
import { translate } from "@/i18n";
import type { Activities } from "./activity";

export function notifyTurns(
  before: Activities,
  after: Activities,
  chatTitle: (id: string) => string,
) {
  for (const [id, now] of Object.entries(after)) {
    const was = before[id];
    if (!was) continue;
    const key = `code:${id}`;
    const notify = (title: string) =>
      notifyInBackground(key, () => ({ title, body: chatTitle(id) }));
    if (now.waits.length > 0) {
      if (was.waits.length === 0) notify("Code is waiting for you");
    } else if (now.running) {
      cancelBackgroundNotification(key);
    } else if (was.running) {
      notify(translate("notifications.replyFinished"));
    }
  }
}
