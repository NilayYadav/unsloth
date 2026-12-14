// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  type ClaudeDesktopStatus,
  ClaudeDesktopUnavailable,
  connectClaudeDesktop,
  disconnectClaudeDesktop,
  fetchClaudeDesktopStatus,
} from "../api/claude-desktop";
import { AgentIcon } from "./agent-command-block";
import { ClaudeDesktopModels } from "./claude-desktop-models";
import { claudeDesktopView } from "./claude-desktop-state";
import { mappingSummary, pinnedModels } from "./desktop-app-models";
import { DesktopAppRunSettings } from "./desktop-app-run-settings";
import { SettingsSection } from "./settings-section";

const POLL_MS = 5000;

type Busy = "connect" | "disconnect" | null;

/** Keep the command builder prominent. Only local, supported Studio sessions can switch apps. */
export function ClaudeDesktopSection() {
  const t = useT();
  const [status, setStatus] = useState<ClaudeDesktopStatus | null>(null);
  const [hidden, setHidden] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [mappingBusy, setMappingBusy] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [mappingError, setMappingError] = useState<string | null>(null);
  const revision = useRef(0);
  const [busy, setBusy] = useState<Busy>(null);
  const [error, setError] = useState<string | null>(null);
  const [notes, setNotes] = useState<string[]>([]);
  const [askRestart, setAskRestart] = useState(false);
  const [pendingRestart, setPendingRestart] = useState(false);
  const mounted = useRef(true);

  const refresh = useCallback(async () => {
    const request = ++revision.current;
    try {
      const next = await fetchClaudeDesktopStatus();
      if (mounted.current && request === revision.current) {
        setStatus(next);
        if (!next.supported || !next.local) setHidden(true);
        if (!next.connected || !next.running) {
          setPendingRestart(false);
        }
      }
    } catch (err) {
      if (
        mounted.current &&
        request === revision.current &&
        err instanceof ClaudeDesktopUnavailable
      ) {
        setHidden(true);
      }
    }
  }, []);

  useEffect(() => {
    if (hidden || busy || mappingBusy) return;
    const first = window.setTimeout(() => void refresh(), 0);
    const timer = window.setInterval(() => void refresh(), POLL_MS);
    return () => {
      ++revision.current;
      window.clearTimeout(first);
      window.clearInterval(timer);
    };
  }, [refresh, hidden, busy, mappingBusy]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const connect = useCallback(async (restart?: boolean) => {
    ++revision.current;
    setBusy("connect");
    setError(null);
    setMappingError(null);
    setNotes([]);
    try {
      const result = await connectClaudeDesktop(restart);
      if (!mounted.current) return;
      setStatus(result.claude);
      if (result.status === "needs_restart") {
        setAskRestart(true);
      } else {
        setPendingRestart(result.status === "pending_restart");
      }
    } catch (err) {
      if (mounted.current) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mounted.current) setBusy(null);
    }
  }, []);

  const disconnect = useCallback(async () => {
    ++revision.current;
    setBusy("disconnect");
    setError(null);
    try {
      const result = await disconnectClaudeDesktop();
      if (!mounted.current) return;
      setStatus(result.claude);
      setNotes(result.notes);
      setMappingError(null);
      setPendingRestart(false);
    } catch (err) {
      if (mounted.current) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (mounted.current) setBusy(null);
    }
  }, []);

  if (hidden || !status) {
    return null;
  }

  const view = claudeDesktopView(status, pendingRestart);
  const summary = mappingSummary(status.mappings, status.model);
  const modelLabel = summary.custom
    ? t("settings.agents.desktopApps.customMapping")
    : summary.model;
  let detail: string;
  switch (view.kind) {
    case "loading":
    case "remote":
    case "unsupported":
      return null;
    case "not_installed":
      detail = view.downloadUrl
        ? t("settings.agents.desktopApps.notInstalled")
        : t("settings.agents.desktopApps.linuxPath");
      break;
    case "held":
      detail = t("settings.agents.desktopApps.heldByCli", {
        pid: String(view.pid ?? "?"),
      });
      break;
    case "connected":
      detail = view.pendingRestart
        ? t("settings.agents.desktopApps.pendingRestart")
        : (modelLabel ?? t("settings.agents.desktopApps.connectedNoModel"));
      break;
    case "idle":
      detail = modelLabel ?? t("settings.agents.desktopApps.idleNoModel");
      break;
  }

  const connected = view.kind === "connected";
  const canConnect = view.kind === "idle" && Boolean(modelLabel);

  return (
    <>
      <SettingsSection
        title={t("settings.agents.desktopApps.claudeName")}
        hideHeading={true}
      >
        <div
          data-testid="claude-desktop-card"
          data-state={view.kind}
          className="flex min-w-0 flex-col gap-2 rounded-2xl border border-border/60 px-3.5 py-3"
        >
          <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-2">
            <AgentIcon logo="anthropic" />
            <div className="flex min-w-0 flex-1 basis-36 flex-col gap-0.5">
              <div className="flex min-w-0 items-center gap-2">
                <span className="truncate text-sm font-medium text-foreground">
                  {t("settings.agents.desktopApps.claudeName")}
                </span>
                <span
                  className={cn(
                    "inline-flex shrink-0 items-center gap-1 rounded-full px-1.5 py-0.5 text-ui-10 font-medium",
                    connected
                      ? "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                      : "bg-muted text-muted-foreground",
                  )}
                >
                  <span
                    aria-hidden={true}
                    className={cn(
                      "size-1.5 rounded-full",
                      connected ? "bg-emerald-500" : "bg-muted-foreground/50",
                    )}
                  />
                  {connected
                    ? t("settings.agents.desktopApps.badgeConnected")
                    : t("settings.agents.desktopApps.badgeOff")}
                </span>
              </div>
              <p
                aria-live="polite"
                title={detail}
                className="text-xs leading-relaxed text-muted-foreground [overflow-wrap:anywhere]"
              >
                {detail}
              </p>
            </div>
            {view.kind === "not_installed" ? (
              view.downloadUrl && (
                <Button asChild={true} size="sm" variant="outline">
                  <a
                    href={view.downloadUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {t("settings.agents.desktopApps.download")}
                    <HugeiconsIcon
                      icon={ArrowUpRight01Icon}
                      className="size-3"
                    />
                  </a>
                </Button>
              )
            ) : connected ? (
              <Button
                size="sm"
                variant="outline"
                disabled={busy !== null || mappingBusy}
                onClick={() => void disconnect()}
              >
                {busy === "disconnect" ? (
                  <Spinner className="size-3.5" />
                ) : null}
                {busy === "disconnect"
                  ? t("settings.agents.desktopApps.disconnecting")
                  : t("settings.agents.desktopApps.disconnect")}
              </Button>
            ) : (
              <Button
                size="sm"
                variant="dark"
                disabled={!canConnect || busy !== null || mappingBusy || dirty}
                onClick={() => void connect()}
              >
                {busy === "connect" ? <Spinner className="size-3.5" /> : null}
                {busy === "connect"
                  ? t("settings.agents.desktopApps.connecting")
                  : t("settings.agents.desktopApps.connect")}
              </Button>
            )}
          </div>
          {view.kind === "idle" || connected ? (
            <Collapsible open={expanded} onOpenChange={setExpanded}>
              <CollapsibleTrigger className="group flex min-h-7 flex-wrap items-center gap-1 rounded-md text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring">
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  aria-hidden={true}
                  className="size-3.5 -rotate-90 transition-transform group-aria-expanded:rotate-0 rtl:rotate-90"
                />
                {t("settings.agents.desktopApps.advanced")}
                {dirty && !mappingBusy ? (
                  <span className="text-amber-700 dark:text-amber-400">
                    {t("settings.agents.desktopApps.unapplied")}
                  </span>
                ) : null}
              </CollapsibleTrigger>
              {/* Keep connected drafts through a collapse or tab switch. The model
                catalog is requested on picker open and run settings on tab open. */}
              <CollapsibleContent
                forceMount={true}
                className="data-[state=closed]:hidden data-[state=open]:animate-none"
              >
                <Tabs
                  defaultValue="models"
                  className="mt-2 min-w-0 border-t border-border/60 pt-3"
                >
                  <TabsList
                    aria-label={t("settings.agents.desktopApps.advanced")}
                    className="h-auto max-w-full"
                  >
                    <TabsTrigger
                      value="models"
                      className="h-auto min-w-0 flex-auto whitespace-normal text-xs [overflow-wrap:anywhere]"
                    >
                      {t("settings.agents.desktopApps.modelMapping")}
                    </TabsTrigger>
                    <TabsTrigger
                      value="run"
                      className="h-auto min-w-0 flex-auto whitespace-normal text-xs [overflow-wrap:anywhere]"
                    >
                      {t("settings.agents.desktopApps.runSettings.title")}
                    </TabsTrigger>
                  </TabsList>
                  <TabsContent
                    value="models"
                    forceMount={true}
                    className="data-[state=inactive]:hidden"
                  >
                    <ClaudeDesktopModels
                      key={view.kind}
                      status={status}
                      disabled={busy !== null}
                      onBusy={setMappingBusy}
                      onDirty={setDirty}
                      onError={setMappingError}
                      onStatus={(next, pending) => {
                        ++revision.current;
                        setStatus(next);
                        if (pending !== undefined) setPendingRestart(pending);
                      }}
                    />
                  </TabsContent>
                  <TabsContent value="run">
                    {expanded ? (
                      <DesktopAppRunSettings
                        preferred={pinnedModels(status.mappings)}
                      />
                    ) : null}
                  </TabsContent>
                </Tabs>
              </CollapsibleContent>
            </Collapsible>
          ) : null}
          {connected ? (
            <p className="text-ui-11 leading-relaxed text-muted-foreground">
              {t("settings.agents.desktopApps.lifecycle")}
            </p>
          ) : null}
          {mappingError && (connected || view.kind === "idle") ? (
            <p role="alert" className="text-xs text-destructive">
              {mappingError}
            </p>
          ) : null}
          {error ? (
            <p
              role="alert"
              className="text-ui-11 leading-relaxed text-destructive"
            >
              {error}
            </p>
          ) : null}
          {notes.map((note) => (
            <p
              key={note}
              className="text-ui-11 leading-relaxed text-muted-foreground"
            >
              {note}
            </p>
          ))}
        </div>
      </SettingsSection>

      <AlertDialog open={askRestart} onOpenChange={setAskRestart}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t("settings.agents.desktopApps.restartTitle")}
            </AlertDialogTitle>
            <AlertDialogDescription>
              {t("settings.agents.desktopApps.restartBody")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <Button
              variant="outline"
              onClick={() => {
                setAskRestart(false);
                void connect(false);
              }}
            >
              {t("settings.agents.desktopApps.restartLater")}
            </Button>
            <AlertDialogAction
              onClick={(event) => {
                event.preventDefault();
                setAskRestart(false);
                void connect(true);
              }}
            >
              {t("settings.agents.desktopApps.restartNow")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
