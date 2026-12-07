#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
# Linux shortcuts go where the desktop looks: $XDG_DATA_HOME/applications and the XDG Desktop dir.
# Runs the real install.sh --shortcuts-only and uninstall.sh against fixture HOMEs.
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
. "$SCRIPT_DIR/_harness.sh"
INSTALL_SH="$SCRIPT_DIR/../../install.sh"
UNINSTALL_SH="$SCRIPT_DIR/../../scripts/uninstall.sh"

echo "=== test_linux_shortcut_xdg_dirs ==="

_TMP_ROOT=$(mktemp -d)
trap 'rm -rf "$_TMP_ROOT"' EXIT

STUB_BIN="$_TMP_ROOT/stubbin"
mkdir -p "$STUB_BIN" "$_TMP_ROOT/run"
printf '#!/bin/sh\necho Linux\n' > "$STUB_BIN/uname"
REAL_GREP=$(command -v grep)
case "$REAL_GREP" in /*) ;; *) REAL_GREP=/usr/bin/grep ;; esac
cat > "$STUB_BIN/grep" <<EOF
#!/bin/sh
for _a in "\$@"; do
    [ "\$_a" = "/proc/version" ] && exit 1
done
exec "$REAL_GREP" "\$@"
EOF
for _tool in pkill sudo; do printf '#!/bin/sh\nexit 0\n' > "$STUB_BIN/$_tool"; done
chmod +x "$STUB_BIN"/*

new_home() {
    _h=$(mktemp -d "$_TMP_ROOT/home.XXXXXX")
    mkdir -p "$_h/.unsloth/studio/unsloth_studio/bin" "$_h/.config"
    printf '#!/bin/sh\nexit 0\n' > "$_h/.unsloth/studio/unsloth_studio/bin/unsloth"
    chmod +x "$_h/.unsloth/studio/unsloth_studio/bin/unsloth"
    printf '%s\n' "$_h"
}

run_as() {
    _h="$1"; _d="$2"; shift 2
    if [ -n "$_d" ]; then
        env -u UNSLOTH_STUDIO_HOME -u STUDIO_HOME -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_STATE_HOME \
            HOME="$_h" XDG_DATA_HOME="$_d" XDG_RUNTIME_DIR="$_TMP_ROOT/run" PATH="$STUB_BIN:$PATH" \
            sh "$@" </dev/null >/dev/null 2>&1
    else
        env -u UNSLOTH_STUDIO_HOME -u STUDIO_HOME -u XDG_CONFIG_HOME -u XDG_CACHE_HOME -u XDG_STATE_HOME \
            -u XDG_DATA_HOME HOME="$_h" XDG_RUNTIME_DIR="$_TMP_ROOT/run" PATH="$STUB_BIN:$PATH" \
            sh "$@" </dev/null >/dev/null 2>&1
    fi
}

present() { if [ -e "$2" ]; then ok "$1"; else bad "$1 (missing: $2)"; fi; }
absent()  { if [ -e "$2" ]; then bad "$1 (present: $2)"; else ok "$1"; fi; }

E=unsloth-studio.desktop

H=$(new_home)
mkdir -p "$H/Schreibtisch" "$H/Desktop"
echo 'XDG_DESKTOP_DIR="$HOME/Schreibtisch"' > "$H/.config/user-dirs.dirs"
run_as "$H" "$H/xdg-data" "$INSTALL_SH" --shortcuts-only || bad "install.sh --shortcuts-only failed"
present "custom data home: menu entry in \$XDG_DATA_HOME/applications" "$H/xdg-data/applications/$E"
absent  "custom data home: nothing written to ~/.local/share/applications" "$H/.local/share/applications/$E"
present "localized Desktop: copy in ~/Schreibtisch" "$H/Schreibtisch/$E"
absent  "localized Desktop: no copy in the unused ~/Desktop" "$H/Desktop/$E"
mkdir -p "$H/xdg-data/applications"
: > "$H/xdg-data/applications/$E"
: > "$H/Schreibtisch/$E"
run_as "$H" "$H/xdg-data" "$UNINSTALL_SH" || bad "uninstall.sh failed"
absent "uninstall: menu entry removed from \$XDG_DATA_HOME/applications" "$H/xdg-data/applications/$E"
absent "uninstall: localized Desktop copy removed" "$H/Schreibtisch/$E"

H=$(new_home)
mkdir -p "$_TMP_ROOT/abs-desk"
echo "XDG_DESKTOP_DIR=\"$_TMP_ROOT/abs-desk\"" > "$H/.config/user-dirs.dirs"
run_as "$H" "" "$INSTALL_SH" --shortcuts-only || bad "install.sh --shortcuts-only failed"
present "absolute Desktop path: copy written there" "$_TMP_ROOT/abs-desk/$E"
: > "$_TMP_ROOT/abs-desk/$E"
run_as "$H" "" "$UNINSTALL_SH" || bad "uninstall.sh failed"
absent "uninstall: absolute Desktop copy removed" "$_TMP_ROOT/abs-desk/$E"

H=$(new_home)
mkdir -p "$H/Desktop"
echo 'XDG_DESKTOP_DIR="$HOME/"' > "$H/.config/user-dirs.dirs"
run_as "$H" "" "$INSTALL_SH" --shortcuts-only || bad "install.sh --shortcuts-only failed"
present "disabled Desktop: menu entry still written" "$H/.local/share/applications/$E"
absent  "disabled Desktop: no copy in HOME" "$H/$E"
absent  "disabled Desktop: no copy in ~/Desktop" "$H/Desktop/$E"
run_as "$H" "" "$UNINSTALL_SH" || bad "uninstall.sh failed with the Desktop disabled"
absent "uninstall: menu entry removed with the Desktop disabled" "$H/.local/share/applications/$E"

H=$(new_home)
mkdir -p "$H/Desktop"
run_as "$H" "relative/data" "$INSTALL_SH" --shortcuts-only || bad "install.sh --shortcuts-only failed"
present "defaults: menu entry in ~/.local/share/applications" "$H/.local/share/applications/$E"
present "defaults: copy in ~/Desktop" "$H/Desktop/$E"
run_as "$H" "" "$UNINSTALL_SH" || bad "uninstall.sh failed"
absent "uninstall: default menu entry removed" "$H/.local/share/applications/$E"
absent "uninstall: default Desktop copy removed" "$H/Desktop/$E"

H=$(new_home)
mkdir -p "$H/.local/share/applications" "$H/Desktop" "$H/Schreibtisch"
: > "$H/.local/share/applications/$E"
: > "$H/Desktop/$E"
echo 'XDG_DESKTOP_DIR="$HOME/Schreibtisch"' > "$H/.config/user-dirs.dirs"
run_as "$H" "$H/xdg-data" "$UNINSTALL_SH" || bad "uninstall.sh failed"
absent "uninstall: legacy ~/.local/share/applications entry removed" "$H/.local/share/applications/$E"
absent "uninstall: legacy ~/Desktop copy removed" "$H/Desktop/$E"

summary
