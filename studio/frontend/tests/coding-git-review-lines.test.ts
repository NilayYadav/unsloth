// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import assert from "node:assert/strict";
import test from "node:test";
import {
  changedLines,
  lineReference,
  patchRows,
  projectPath,
  selectDiffLines,
} from "../src/features/coding/git-review-lines.ts";
import { changedTreeRows } from "../src/features/coding/project-files.ts";

const patch = [
  "diff --git a/hub/download.py b/hub/download.py",
  "--- a/hub/download.py",
  "+++ b/hub/download.py",
  "@@ -7,2 +18,3 @@",
  " keep",
  "-old",
  "+new",
  "+++counter",
  "@@ -30 +41 @@",
  "-other",
  "+changed",
  "",
].join("\n");
const rows = patchRows(patch);

test("a repository path is named from the project folder the agent works in", () => {
  const named = (project: string, path: string, checkout = "/repo") =>
    projectPath(checkout, project, path);
  assert.equal(named("/repo", "pkg/web/w.js"), "pkg/web/w.js");
  assert.equal(named("/repo/pkg/web", "pkg/web/src/w.js"), "src/w.js");
  assert.equal(named("/repo/pkg/web", "pkg/api/a.py"), "../api/a.py");
  assert.equal(named("/repo/pkg/web", "README.md"), "../../README.md");
  assert.equal(named("C:\\Work\\repo\\pkg", "pkg/a b.ts", "c:/work/repo"), "a b.ts");
  assert.equal(named("/elsewhere", "pkg/w.js"), "pkg/w.js");
});

test("lines picked in a diff become an @file reference in new-file numbers", () => {
  const picked = selectDiffLines(rows, 7, 5);
  assert.ok(picked);
  assert.equal(
    lineReference("hub/download.py", picked.range),
    "@hub/download.py:19-20",
  );
  const single = selectDiffLines(rows, 4);
  assert.ok(single);
  assert.equal(
    lineReference("hub/download.py", single.range),
    "@hub/download.py:18",
  );
});

test("a reference to only removed lines names them as removed, not as current lines", () => {
  const picked = selectDiffLines(rows, 5);
  assert.ok(picked);
  assert.equal(
    lineReference("hub/download.py", picked.range),
    "@hub/download.py (removed line 8)",
  );
});

test("a path with spaces is quoted the way the composer writes file mentions", () => {
  assert.equal(
    lineReference("docs/read me.md", { side: "new", start: 44, end: 46 }),
    '@"docs/read me.md":44-46',
  );
});

test("a selection never crosses a hunk header and headers are not lines", () => {
  assert.equal(selectDiffLines(rows, 2), null);
  const picked = selectDiffLines(rows, 9, 5);
  assert.ok(picked);
  assert.deepEqual([picked.first, picked.last], [9, 9]);
  assert.deepEqual(picked.range, { side: "old", start: 30, end: 30 });
});

test("only added lines are marked as changed, in the file's own numbering", () => {
  assert.deepEqual(
    [...changedLines(patch)].sort((a, b) => a - b),
    [19, 20, 41],
  );
});

test("the Changed tree nests each changed file under its folders", () => {
  assert.deepEqual(
    changedTreeRows([
      "hub/workers/download.py",
      "CHANGELOG.md",
      "hub/a.py",
    ]).map(
      (row) =>
        `${"  ".repeat(row.depth)}${row.entry.name}${row.entry.kind === "directory" ? "/" : ""}`,
    ),
    ["hub/", "  workers/", "    download.py", "  a.py", "CHANGELOG.md"],
  );
});
