// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { CodingHttpError } from "../src/features/coding/errors.ts";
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

test("a commit whose hook outlives Studio's reply is reported by how it ended", async () => {
  const commit = async (status: number, receipts: ({ status: string; reply?: object; error?: object } | null)[]) => {
    const calls: string[] = [];
    const client = createGitWorkspaceClient(
      "source",
      {
        async command() {
          calls.push("commit");
          throw new CodingHttpError(status, "Coding didn't respond in time.");
        },
        async commandReceipt(conversation_id, operation_id) {
          calls.push("receipt");
          const next = receipts.shift();
          if (!next) throw new Error("Failed to fetch");
          const { reply, ...receipt } = next;
          const result = reply && { conversation_id, operation_id, outcome: "display", text: JSON.stringify(reply) };
          return { conversation_id, operation_id, ...receipt, result } as never;
        },
      },
      0,
    );
    const result = await client.commit({ title: "Slow hook", body: "" }).catch((e) => e.message);
    return [result, ...calls];
  };
  assert.deepEqual(
    await commit(504, [{ status: "pending" }, { status: "completed", reply: { ok: true, head: "abc" } }]),
    [{ ok: true, head: "abc" }, "commit", "receipt", "receipt"],
  );
  assert.deepEqual(
    await commit(504, [{ status: "failed", error: { code: "failed", message: "The hook refused." } }]),
    ["The hook refused.", "commit", "receipt"],
  );
  assert.deepEqual(
    (await commit(504, [{ status: "pending" }, null, { status: "completed", reply: { ok: true } }]))[0],
    { ok: true },
    "one failed check says nothing about the commit",
  );
  assert.deepEqual(await commit(504, []), ["Coding didn't respond in time.", "commit", ...Array(5).fill("receipt")]);
  assert.deepEqual(await commit(409, []), ["Coding didn't respond in time.", "commit"]);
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
