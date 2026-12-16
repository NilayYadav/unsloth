// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  decideTelegramPairing,
  loadTelegram,
  removeTelegramToken,
  removeTelegramUser,
  updateTelegram,
} from "../api/telegram";
import {
  BOT_FATHER_URL,
  type TelegramState,
  type TelegramStatus,
  isTelegramBotToken,
  telegramPollDelay,
} from "../api/telegram-state";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

const DOT: Record<TelegramState, string> = {
  off: "bg-muted-foreground",
  starting: "animate-pulse bg-blue-500",
  running: "bg-emerald-500",
  conflict: "bg-amber-500",
  unauthorized: "bg-red-500",
  error: "bg-red-500",
};

function TelegramPeople({
  status,
  busy,
  perform,
}: {
  status: TelegramStatus;
  busy: boolean;
  perform: (request: () => Promise<TelegramStatus>) => Promise<boolean>;
}) {
  const t = useT();
  return (
    <>
      {status.pending.length > 0 ? (
        <SettingsRow
          label={t("telegram.pendingLabel")}
          description={t("telegram.pendingDescription")}
          below={
            <ul className="flex w-full flex-col gap-1.5 pt-1">
              {status.pending.map((entry) => (
                <li
                  key={entry.code}
                  className="flex items-center justify-between gap-3 text-sm"
                >
                  <span className="min-w-0 truncate">
                    {entry.name}{" "}
                    <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                      {entry.code}
                    </code>
                  </span>
                  <span className="flex shrink-0 gap-2">
                    <Button
                      type="button"
                      size="sm"
                      variant="dark"
                      disabled={busy}
                      onClick={() =>
                        perform(() => decideTelegramPairing(entry.code, true))
                      }
                    >
                      {t("telegram.approve")}
                    </Button>
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={busy}
                      onClick={() =>
                        perform(() => decideTelegramPairing(entry.code, false))
                      }
                    >
                      {t("telegram.deny")}
                    </Button>
                  </span>
                </li>
              ))}
            </ul>
          }
        />
      ) : null}

      <SettingsRow
        label={t("telegram.usersLabel")}
        description={
          status.users.length > 0
            ? t("telegram.dmOnly")
            : t("telegram.usersEmpty")
        }
        below={
          status.users.length > 0 ? (
            <ul className="flex w-full flex-col gap-1.5 pt-1">
              {status.users.map((user) => (
                <li
                  key={user.id}
                  className="flex items-center justify-between gap-3 text-sm"
                >
                  <span className="min-w-0 truncate">{user.name}</span>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    disabled={busy}
                    onClick={() => perform(() => removeTelegramUser(user.id))}
                  >
                    {t("telegram.remove")}
                  </Button>
                </li>
              ))}
            </ul>
          ) : null
        }
      />
    </>
  );
}

export function TelegramSection() {
  const t = useT();
  const [status, setStatus] = useState<TelegramStatus | null>(null);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const [revision, setRevision] = useState(0);
  const epoch = useRef(0);

  // biome-ignore lint/correctness/useExhaustiveDependencies: revision restarts polling after a change
  useEffect(() => {
    let stopped = false;
    let timer: number | null = null;
    const poll = () => {
      const seen = epoch.current;
      loadTelegram()
        .then((next) => {
          if (!stopped && seen === epoch.current) {
            setStatus(next);
          }
          return next;
        })
        .catch(() => null)
        .then((next) => {
          if (!stopped) {
            timer = window.setTimeout(poll, telegramPollDelay(next));
          }
        });
    };
    poll();
    return () => {
      stopped = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [revision]);

  const perform = useCallback(
    async (request: () => Promise<TelegramStatus>) => {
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
    },
    [],
  );

  const saveToken = async () => {
    if (!isTelegramBotToken(token)) {
      setFailure(t("telegram.invalidToken"));
      return;
    }
    if (await perform(() => updateTelegram({ token: token.trim() }))) {
      setToken("");
    }
  };

  const state = status?.state ?? "off";
  const stateText =
    state === "running" && status?.username
      ? t("telegram.runningAs", { name: `@${status.username}` })
      : state === "error" && status?.error
        ? t("telegram.error", { error: status.error })
        : t(`telegram.state.${state}`);
  const badge = (
    <output
      className="flex items-center gap-1.5 text-xs font-normal text-muted-foreground"
      aria-live="polite"
    >
      <span className={cn("size-2 rounded-full", DOT[state])} />
      {t(`telegram.badge.${state}`)}
    </output>
  );

  return (
    <SettingsSection
      title={t("telegram.title")}
      description={t("telegram.description")}
      badge={badge}
    >
      <SettingsRow
        label={t("telegram.setupLabel")}
        description={t("telegram.setup")}
      >
        <a
          href={BOT_FATHER_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-0.5 text-sm font-medium text-muted-foreground hover:text-foreground"
        >
          @BotFather
          <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
        </a>
      </SettingsRow>

      <SettingsRow
        label={t("telegram.tokenLabel")}
        description={t("telegram.tokenDescription")}
        below={
          <form
            className="flex w-full items-center gap-2 pt-1"
            onSubmit={(event) => {
              event.preventDefault();
              saveToken();
            }}
          >
            <Input
              type="password"
              autoComplete="off"
              spellCheck={false}
              value={token}
              onChange={(event) => setToken(event.target.value)}
              placeholder={
                status?.configured
                  ? t("telegram.tokenSavedPlaceholder")
                  : "123456789:AA…"
              }
              aria-label={t("telegram.tokenLabel")}
            />
            <Button
              type="submit"
              size="sm"
              variant="dark"
              disabled={busy || !token.trim()}
            >
              {t("telegram.save")}
            </Button>
            {status?.configured ? (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={busy}
                onClick={() => perform(removeTelegramToken)}
              >
                {t("telegram.remove")}
              </Button>
            ) : null}
          </form>
        }
      />
      {failure ? (
        <p className="py-1.5 text-xs leading-snug text-destructive">
          {failure}
        </p>
      ) : null}

      {status?.configured ? (
        <>
          <SettingsRow label={t("telegram.botLabel")} description={stateText}>
            <Button
              type="button"
              size="sm"
              variant={status.enabled ? "outline" : "dark"}
              disabled={busy}
              onClick={() =>
                perform(() => updateTelegram({ enabled: !status.enabled }))
              }
            >
              {status.enabled ? t("telegram.stop") : t("telegram.start")}
            </Button>
          </SettingsRow>

          <SettingsRow
            label={t("telegram.allowTools")}
            description={t("telegram.allowToolsDescription")}
          >
            <Switch
              checked={status.allowTools}
              disabled={busy}
              onCheckedChange={(allowTools) =>
                perform(() => updateTelegram({ allowTools }))
              }
              aria-label={t("telegram.allowTools")}
            />
          </SettingsRow>

          <TelegramPeople status={status} busy={busy} perform={perform} />
        </>
      ) : null}
    </SettingsSection>
  );
}
