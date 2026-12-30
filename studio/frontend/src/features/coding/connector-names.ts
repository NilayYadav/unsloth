// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import { listMcpServers, subscribeToMcpServerMutationSettlements } from "@/features/chat";
import { useEffect } from "react";
import { create } from "zustand";
import type { CodingRow } from "./run-types";
import { connectorCall } from "./transcript-model";

const useNames = create<{ names: ReadonlyMap<string, string> }>(() => ({ names: new Map() }));
const asked = new Set<string>();

function load() {
  void listMcpServers().then(
    (rows) => useNames.setState({ names: new Map(rows.map((row) => [row.id, row.display_name])) }),
    () => undefined,
  );
}

subscribeToMcpServerMutationSettlements(() => {
  if (asked.size) load();
});

/** Names of the connectors these rows call, by id. */
export function useConnectorNames(rows: readonly CodingRow[]): ReadonlyMap<string, string> {
  const names = useNames((state) => state.names);
  useEffect(() => {
    const missing = rows.flatMap((row) => {
      const id = connectorCall(row.tool)?.id;
      return id && !names.has(id) && !asked.has(id) ? [id] : [];
    });
    if (!missing.length) return;
    for (const id of missing) asked.add(id);
    load();
  }, [rows, names]);
  return names;
}
