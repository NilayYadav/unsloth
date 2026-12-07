// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import { register } from "node:module";
import { test } from "node:test";

register("./helpers/browser-store-resolver.mjs", import.meta.url);
const { chatTabs, currentEntry, showsPinnedPage, useBrowserStore } = await import("../src/features/browser/store.ts");

const GUIDE = { id: "pin-guide", url: "https://example.com/guide", title: "Guide" };

const address = (tabId: string) => {
  const tab = useBrowserStore.getState().tabs.find((candidate) => candidate.id === tabId);
  const entry = tab && currentEntry(tab);
  return entry?.kind === "web" ? (tab?.displayUrl ?? entry.url) : null;
};
const tabCount = () => chatTabs(useBrowserStore.getState()).length;
const pinnedTab = (tabId: string) => useBrowserStore.getState().tabs.find((tab) => tab.id === tabId)!;

test("a pin whose tab moved away opens its saved address again; the other page stays in its tab", () => {
  const store = useBrowserStore.getState();
  store.openUrl(GUIDE.url, { newTab: true });
  const movedId = useBrowserStore.getState().activeTabId ?? "";
  store.setTabPinned(movedId, GUIDE.id);
  store.navigate(movedId, { url: "https://example.org/manual" });
  const tabs = tabCount();

  store.openPinned(GUIDE.id, GUIDE.url, GUIDE.title);
  const openedId = useBrowserStore.getState().activeTabId ?? "";
  assert.equal(address(openedId), GUIDE.url);
  assert.equal(address(movedId), "https://example.org/manual");
  assert.equal(tabCount(), tabs + 1);
  assert.equal(showsPinnedPage(pinnedTab(openedId), GUIDE), true);
  assert.equal(showsPinnedPage(pinnedTab(movedId), GUIDE), false);
});

test("a tab still showing the pin is reused, even at another fragment", () => {
  const store = useBrowserStore.getState();
  store.openPinned(GUIDE.id, GUIDE.url, GUIDE.title);
  const tabId = useBrowserStore.getState().activeTabId ?? "";
  store.updateTab(tabId, { displayUrl: `${GUIDE.url}#install`, loading: false });
  const history = pinnedTab(tabId).history.length;
  store.newTab();
  const tabs = tabCount();

  store.openPinned(GUIDE.id, GUIDE.url, GUIDE.title);
  assert.equal(useBrowserStore.getState().activeTabId, tabId);
  assert.equal(tabCount(), tabs);
  assert.equal(pinnedTab(tabId).history.length, history);
  assert.equal(address(tabId), `${GUIDE.url}#install`);
});
