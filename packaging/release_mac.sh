#!/bin/zsh
# Builds dist/TubeTracker-Mac.dmg and tries the app out of it as a person would (packaging/selftest.py), with nothing of
# this computer's on its path.  packaging/release_mac.sh [publish]   (publish: puts it on the GitHub releases page)
# Needs: .venv/bin/pip install pyinstaller==6.22.3 dmgbuild==1.6.7
set -e
cd "${0:A:h}/.."
version=$(.venv/bin/python -c "from tubetracker.app import VERSION; print(VERSION)")
rm -rf build dist check && mkdir -p check/runs check/home check/mnt
.venv/bin/python -m PyInstaller --noconfirm packaging/TubeTracker.spec > check/build.log 2>&1
rm -rf build dist/TubeTracker
.venv/bin/dmgbuild -s packaging/dmg_settings.py TubeTracker dist/TubeTracker-Mac.dmg
rm -rf dist/TubeTracker.app
hdiutil attach -quiet -nobrowse -mountpoint check/mnt dist/TubeTracker-Mac.dmg
ditto check/mnt/TubeTracker.app check/TubeTracker.app
hdiutil detach -quiet check/mnt
codesign --verify --deep --strict check/TubeTracker.app
# an ordinary app, with a Dock icon, a menu bar and the keyboard: by its Info.plist, and as macOS sees it once started
if [[ $(/usr/libexec/PlistBuddy -c "Print :LSBackgroundOnly" check/TubeTracker.app/Contents/Info.plist 2>/dev/null) == true ]]; then
  echo "The app is marked background-only (LSBackgroundOnly)"; exit 1
fi
open -n -g check/TubeTracker.app --args --runs "$PWD/check/runs"
pid=""; for i in {1..90}; do pid=$(pgrep -f "$PWD/check/TubeTracker.app/Contents/MacOS/TubeTracker" | head -1); [[ -n $pid ]] && break; sleep 1; done
kind=""; for i in {1..90}; do kind=$(lsappinfo info -only ApplicationType -pid "$pid" 2>/dev/null || true); [[ $kind == *'="'* ]] && break; sleep 1; done
kill "$pid" 2>/dev/null || true
if [[ $kind != *Foreground* ]]; then
  echo "The app does not start as an ordinary app (macOS says: $kind)"; exit 1
fi
env -i HOME="$PWD/check/home" PATH=/usr/bin:/bin TMPDIR="$TMPDIR" \
  check/TubeTracker.app/Contents/MacOS/TubeTracker --selftest "$PWD/check/report.json" "$PWD/check/runs" || true
cat check/report.json
.venv/bin/python -c "import json, sys; sys.exit(not json.load(open('check/report.json'))['ok'])"
rm -rf check/TubeTracker.app check/home
echo "TubeTracker $version works: dist/TubeTracker-Mac.dmg"
if [[ $1 == publish ]]; then
  if [[ -n $(git status --porcelain --untracked-files=no) ]]; then   # the release is tagged at HEAD: it must be what was built
    echo "Not published: there are uncommitted changes. Commit them and run this again."; exit 1
  fi
  gh release create "app-$version" dist/TubeTracker-Mac.dmg -R tucana1/TubeTracker --target "$(git rev-parse HEAD)" \
    --title "TubeTracker $version" --notes-file packaging/RELEASE_NOTES.md --latest
fi
