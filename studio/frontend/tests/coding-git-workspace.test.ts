// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { createGitWorkspaceClient } from "../src/features/coding/git-workspace-client.ts";

test("the branch control and panel share an in-flight comparison and a later refresh reads Git again", async () => {
  let calls = 0;
  const client = createGitWorkspaceClient("source", {
    async command(id, name, tail, operation_id) {
      calls++;
      assert.equal(name, "dev.mimir.git-workspace:git-workspace");
      assert.deepEqual(JSON.parse(tail), {
        op: "changes",
        comparison: "task",
        offset: 0,
      });
      return {
        conversation_id: id,
        operation_id,
        outcome: "display",
        text: JSON.stringify({
          files: [],
          base: "123",
          total: 0,
          additions: 0,
          deletions: 0,
          next_offset: null,
        }),
      };
    },
  });
  const first = client.changes("task");
  assert.equal(first, client.changes("task"));
  await first;
  assert.equal(calls, 1);
  await client.changes("task");
  assert.equal(calls, 2);
});

test("a comparison's changed files include every page Git lists", async () => {
  const offsets: number[] = [];
  const file = (path: string) => ({
    path,
    status: "modified",
    additions: 1,
    deletions: 0,
  });
  const client = createGitWorkspaceClient("source", {
    async command(id, _name, tail, operation_id) {
      const { offset } = JSON.parse(tail);
      offsets.push(offset);
      const page =
        offset === 0
          ? { files: [file("a.ts"), file("b.ts")], next_offset: 2 }
          : { files: [file("c.ts")], next_offset: null };
      return {
        conversation_id: id,
        operation_id,
        outcome: "display",
        text: JSON.stringify({
          ...page,
          base: "123",
          total: 3,
          additions: 3,
          deletions: 0,
        }),
      };
    },
  });
  const changes = await client.changes("uncommitted");
  assert.deepEqual(
    changes.files.map((item) => item.path),
    ["a.ts", "b.ts", "c.ts"],
  );
  assert.deepEqual(offsets, [0, 2]);
});

test("a long patch is joined from its parts, and starts again when the file changed meanwhile", async () => {
  const parts = async (replies: object[]) => {
    const asked: unknown[] = [];
    const client = createGitWorkspaceClient("source", {
      async command(conversation_id, _name, tail, operation_id) {
        const { offset, revision } = JSON.parse(tail);
        asked.push([offset, revision]);
        return { conversation_id, operation_id, outcome: "display", text: JSON.stringify(replies.shift()) };
      },
    });
    const patch = await client.patch("uncommitted", { path: "a.py", status: "modified", additions: 1, deletions: 0 });
    return { patch, asked };
  };
  const text = (value: string, next_offset: number | null) => ({ kind: "text", text: value, revision: "r1", next_offset });
  const whole = await parts([text("one ", 4), text("two ", 8), text("three", null)]);
  assert.equal((whole.patch as { text: string }).text, "one two three");
  assert.deepEqual(whole.asked, [[undefined, undefined], [4, "r1"], [8, "r1"]]);
  const changed = { kind: "refresh_required" };
  const again = await parts([text("old ", 4), changed, text("new ", 4), text("text", null)]);
  assert.equal((again.patch as { text: string }).text, "new text");
  assert.deepEqual(again.asked, [[undefined, undefined], [4, "r1"], [undefined, undefined], [4, "r1"]]);
  const busy = await parts([1, 2, 3].flatMap(() => [text("one ", 4), changed]));
  assert.equal(busy.patch.kind, "refresh_required");
  assert.equal((await parts([{ kind: "too_large" }])).patch.kind, "too_large");
});

test("a clipped patch is rejected and its rename and untracked selectors reach Git", async () => {
  const client = createGitWorkspaceClient("source", {
    async command(id, _name, tail, operation_id) {
      assert.deepEqual(JSON.parse(tail), {
        op: "patch",
        comparison: "task",
        path: "next",
        old_path: "before",
        untracked: false,
      });
      return {
        conversation_id: id,
        operation_id,
        outcome: "display",
        text: "{}",
        clipped: true,
      };
    },
  });
  await assert.rejects(
    client.patch("task", {
      status: "renamed",
      path: "next",
      old_path: "before",
      additions: 0,
      deletions: 0,
    }),
    /incomplete/,
  );
});

test("an unrelated worktree result cannot navigate the active conversation", async () => {
  const client = createGitWorkspaceClient("source", {
    async command(id, _name, _tail, operation_id) {
      return {
        conversation_id: id,
        operation_id,
        outcome: "display",
        text: JSON.stringify({
          checkout: "/somewhere",
          id: "another-task",
          head: "abc",
          branch: "mimir/another-task",
          base: "abc",
          base_branch: "main",
          linked_worktree: true,
        }),
      };
    },
  });
  await assert.rejects(
    client.create("task"),
    /confirm the worktree was created/,
  );
});

test("git is available under the short or the qualified command name", async () => {
  for (const name of ["git-workspace", "dev.mimir.git-workspace:git-workspace"]) {
    const client = createGitWorkspaceClient("source", {
      async commands(id) {
        return {
          conversation_id: id,
          commands: [
            { name, aliases: [], description: "", argument: null, availability: "any" },
          ],
        };
      },
    });
    assert.equal(await client.available(), true);
  }
});
