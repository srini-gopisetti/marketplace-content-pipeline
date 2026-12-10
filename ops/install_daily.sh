#!/bin/sh
# Install (or reinstall) the daily email job for this user. Undo: ops/install_daily.sh --remove
#
# launchd starts ~/Applications/Content Pipeline Daily.app, which runs daily_report.py.
# macOS won't let a background python read ~/Documents; the app asks once
# ("would like to access files in your Documents folder": Allow) and keeps that permission.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
APP="$HOME/Applications/Content Pipeline Daily.app"
DEST="$HOME/Library/LaunchAgents/com.northwind.contentpipeline.daily.plist"
launchctl bootout "gui/$(id -u)" "$DEST" 2>/dev/null || true
if [ "$1" = "--remove" ]; then rm -f "$DEST"; rm -rf "$APP"; echo "removed"; exit 0; fi
mkdir -p "$HOME/Applications" "$ROOT/reports/_daily"
[ -d "$APP" ] || osacompile -o "$APP" -e "do shell script \"cd '$ROOT' && ./.venv/bin/python -W ignore daily_report.py >> reports/_daily/launchd.out.log 2>> reports/_daily/launchd.err.log\""
sed "s#/Users/[^/]*/Applications/#$HOME/Applications/#" "$HERE/com.northwind.contentpipeline.daily.plist" > "$DEST"
launchctl bootstrap "gui/$(id -u)" "$DEST"
echo "installed: daily at 9:00. First time, run it once and click Allow: open \"$APP\""
