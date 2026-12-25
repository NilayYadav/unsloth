#!/bin/bash
# mk.sh NEW OLD : writes the workflow; the payload holds only public things (two release tags, a test script, a Wikipedia text)
cd "$(dirname "$0")" || exit 1
cat > .github/workflows/m1.yml <<Y
name: macOS arm64 packages
on: push
jobs:
  m1:
    runs-on: macos-15
    timeout-minutes: 170
    steps:
      - uses: actions/checkout@v4
      - run: python3 -u m1.py $1 $2
      - if: always()
        uses: actions/upload-artifact@v4
        with: { name: result, path: out }
Y
