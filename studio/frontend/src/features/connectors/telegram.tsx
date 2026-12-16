// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { ConnectionStatusLine } from "@/features/chat";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Trash2Icon } from "lucide-react";
import { type ReactNode, useEffect, useState } from "react";
import type { ConnectionStatus } from "../chat/connection-status";
import { SecretInput } from "./connector-connect";
import { ConnectorError, ConnectorLogo, FieldRow, SubpageHeader } from "./connector-layout";
import {
  decideTelegramPairing,
  removeTelegramToken,
  removeTelegramUser,
  updateTelegram,
} from "./telegram-api";
import {
  BOT_FATHER_URL,
  TELEGRAM_TONE,
  type TelegramStatus,
  isTelegramBotToken,
} from "./telegram-state";
import type { Perform, TelegramChannel } from "./use-telegram-channel";

export const TELEGRAM_ID = "telegram";

function useStatusLine(status: TelegramStatus): ConnectionStatus & { text: string } {
  const t = useT();
  const { state, username, error } = status;
  return {
    tone: TELEGRAM_TONE[state],
    label: t(`telegram.badge.${state}`),
    detail: state === "running" && username ? `@${username}` : state === "off" ? undefined : (error ?? undefined),
    text:
      state === "running" && username
        ? t("telegram.runningAs", { name: `@${username}` })
        : state === "error" && error
          ? t("telegram.error", { error })
          : t(`telegram.state.${state}`),
  };
}

export function TelegramRow({ status, busy, onOpen, onStart }: {
  status: TelegramStatus;
  busy: boolean;
  onOpen: () => void;
  onStart: () => void;
}) {
  const t = useT();
  const line = useStatusLine(status);
  return (
    <div data-connector-server={TELEGRAM_ID} className="flex min-w-0 items-center gap-1 px-2.5 py-2 @min-[520px]:gap-3">
      <button
        type="button"
        onClick={onOpen}
        aria-label={`${t("shell.search.footer.open")} ${t("telegram.title")}`}
        className="flex min-w-0 flex-1 items-center gap-3 rounded-xl p-1.5 text-start transition-colors hover:bg-muted/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <ConnectorLogo connectorId={TELEGRAM_ID} name={t("telegram.title")} />
        <div className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span className="truncate text-sm font-medium">{t("telegram.title")}</span>
          <ConnectionStatusLine status={line} className="flex-wrap overflow-hidden [overflow-wrap:anywhere]" />
        </div>
      </button>
      {!status.enabled && (
        <Button type="button" size="sm" variant="outline" className="h-8 px-3 text-xs" disabled={busy} onClick={onStart}>
          {t("telegram.start")}
        </Button>
      )}
    </div>
  );
}

function ListSection({ title, description, children }: { title: string; description: string; children?: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-2" data-settings-label={title}>
      <div className="flex flex-col gap-0.5">
        <h2 className="font-heading text-base font-semibold">{title}</h2>
        <p className="text-xs leading-relaxed text-muted-foreground">{description}</p>
      </div>
      {children && (
        <ul className="flex flex-col divide-y divide-border/60 rounded-2xl border border-border/80 px-4">{children}</ul>
      )}
    </section>
  );
}

function TelegramSetup({ busy, perform, onBack, onInvalid }: {
  busy: boolean;
  perform: Perform;
  onBack: () => void;
  onInvalid: () => void;
}) {
  const t = useT();
  const [token, setToken] = useState("");
  return (
    <form
      className="flex w-full max-w-[calc(640px*var(--ui-space-scale,1))] flex-col gap-5"
      onSubmit={(event) => {
        event.preventDefault();
        if (!isTelegramBotToken(token)) onInvalid();
        else void perform(() => updateTelegram({ token: token.trim() }));
      }}
    >
      <fieldset disabled={busy} className="flex min-w-0 flex-col gap-5 border-t border-border/70 pt-5">
        <div className="flex flex-col gap-0.5">
          <p className="text-sm font-medium">{t("telegram.setupLabel")}</p>
          <p className="text-xs leading-relaxed text-muted-foreground">
            {t("telegram.setup")}{" "}
            <button
              type="button"
              onClick={() => openExternalLink(BOT_FATHER_URL)}
              className="inline-flex items-center gap-0.5 rounded-sm font-medium text-foreground underline-offset-2 hover:underline"
            >
              @BotFather
              <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
            </button>
          </p>
        </div>
        <FieldRow stacked id="telegram-token" label={t("telegram.tokenLabel")} description={t("telegram.tokenDescription")}>
          <SecretInput id="telegram-token" value={token} placeholder="123456789:AA…" token onChange={setToken} />
        </FieldRow>
      </fieldset>
      <div className="flex justify-end gap-2 border-t border-border/70 pt-4">
        <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={busy}>
          {t("common.cancel")}
        </Button>
        <Button type="submit" variant="primary" size="sm" disabled={busy || !token.trim()} data-connector-submit="">
          {busy ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
          {t("settings.connectors.connect")}
        </Button>
      </div>
    </form>
  );
}

function TelegramSettings({ status, busy, perform, text, onRemoved }: {
  status: TelegramStatus;
  busy: boolean;
  perform: Perform;
  text: string;
  onRemoved: () => void;
}) {
  const t = useT();
  const rowClass = "flex items-center justify-between gap-3 py-2.5 text-sm";
  return (
    <>
      <section className="flex flex-col divide-y divide-border/60 rounded-2xl border border-border/80 px-4 py-0.5">
        <FieldRow label={t("telegram.botLabel")} description={text}>
          <div className="flex justify-end @max-[480px]:justify-start">
            <Button
              type="button"
              size="sm"
              variant={status.enabled ? "outline" : "primary"}
              disabled={busy}
              onClick={() => perform(() => updateTelegram({ enabled: !status.enabled }))}
            >
              {status.enabled ? t("telegram.stop") : t("telegram.start")}
            </Button>
          </div>
        </FieldRow>
        <FieldRow id="telegram-tools" label={t("telegram.allowTools")} description={t("telegram.allowToolsDescription")}>
          <div className="flex justify-end @max-[480px]:justify-start">
            <Switch
              id="telegram-tools"
              checked={status.allowTools}
              disabled={busy}
              onCheckedChange={(allowTools) => perform(() => updateTelegram({ allowTools }))}
            />
          </div>
        </FieldRow>
      </section>

      {status.pending.length > 0 && (
        <ListSection title={t("telegram.pendingLabel")} description={t("telegram.pendingDescription")}>
          {status.pending.map((entry) => (
            <li key={entry.code} className={rowClass} data-telegram-pairing={entry.code}>
              <span className="flex min-w-0 items-center gap-2">
                <span className="truncate">{entry.name}</span>
                <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">{entry.code}</code>
              </span>
              <span className="flex shrink-0 gap-2">
                <Button
                  type="button" size="sm" variant="primary" disabled={busy}
                  onClick={() => perform(() => decideTelegramPairing(entry.code, true))}
                >
                  {t("telegram.approve")}
                </Button>
                <Button
                  type="button" size="sm" variant="outline" disabled={busy}
                  onClick={() => perform(() => decideTelegramPairing(entry.code, false))}
                >
                  {t("telegram.deny")}
                </Button>
              </span>
            </li>
          ))}
        </ListSection>
      )}

      <ListSection
        title={t("telegram.usersLabel")}
        description={status.users.length > 0 ? t("telegram.dmOnly") : t("telegram.usersEmpty")}
      >
        {status.users.length > 0 &&
          status.users.map((user) => (
            <li key={user.id} className={rowClass} data-telegram-user={user.id}>
              <span className="min-w-0 truncate">{user.name}</span>
              <Button
                type="button" size="sm" variant="outline" disabled={busy}
                onClick={() => perform(() => removeTelegramUser(user.id))}
              >
                {t("telegram.remove")}
              </Button>
            </li>
          ))}
      </ListSection>

      <div className="flex justify-start border-t border-border/60 pt-4">
        <Button
          type="button" size="sm" variant="ghost" className="text-destructive hover:text-destructive" disabled={busy}
          onClick={async () => {
            if (await perform(removeTelegramToken)) onRemoved();
          }}
        >
          <Trash2Icon className="size-3.5" />
          {t("settings.connectors.remove")}
        </Button>
      </div>
    </>
  );
}

export function TelegramView({ channel, onBack }: { channel: TelegramChannel; onBack: () => void }) {
  const t = useT();
  const { status, busy, failure, setFailure, perform } = channel;
  const off: TelegramStatus = {
    configured: false, enabled: false, allowTools: false, state: "off", username: null, error: null, users: [], pending: [],
  };
  const line = useStatusLine(status ?? off);
  useEffect(() => () => setFailure(null), [setFailure]);
  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-5" data-connector-telegram="">
      <SubpageHeader onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-5 pb-6">
        <div className="flex items-start gap-3.5">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-2xl border border-border/60 bg-muted/40">
            <ConnectorLogo connectorId={TELEGRAM_ID} name={t("telegram.title")} className="size-6" />
          </span>
          <div className="flex min-w-0 flex-1 flex-col gap-1">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <h1 className="text-xl font-semibold font-heading">{t("telegram.title")}</h1>
              {status?.configured && <ConnectionStatusLine status={{ ...line, detail: undefined }} />}
            </div>
            <p className="text-sm leading-relaxed text-muted-foreground">{t("telegram.description")}</p>
          </div>
        </div>
        {failure && <ConnectorError>{failure}</ConnectorError>}
        {!status ? (
          <div role="status" className="flex items-center gap-2 py-3 text-sm text-muted-foreground">
            <Spinner className="size-4" />
            {t("common.loading")}
          </div>
        ) : status.configured ? (
          <TelegramSettings status={status} busy={busy} perform={perform} text={line.text} onRemoved={onBack} />
        ) : (
          <TelegramSetup
            busy={busy}
            perform={perform}
            onBack={onBack}
            onInvalid={() => setFailure(t("telegram.invalidToken"))}
          />
        )}
      </div>
    </div>
  );
}
