#!/usr/bin/env bash
# Build the work binary as a minimal .app bundle with a stable CFBundleIdentifier.
# TCC (Accessibility) grants persist across rebuilds because the bundle ID is
# the primary key — the binary content can change freely.
#
# Usage:
#   scripts/bundle.sh            # release build
#   BUILD_PROFILE=debug scripts/bundle.sh

set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

BIN_NAME="work"
APP_NAME="work"
BUNDLE_ID="org.pdoom.work"

BUILD_PROFILE="${BUILD_PROFILE:-release}"
case "$BUILD_PROFILE" in
  release)
    cargo build --release --bin "$BIN_NAME"
    SRC_BIN="$ROOT/target/release/$BIN_NAME"
    ;;
  debug)
    cargo build --bin "$BIN_NAME"
    SRC_BIN="$ROOT/target/debug/$BIN_NAME"
    ;;
  *)
    echo "BUILD_PROFILE must be release or debug, got: $BUILD_PROFILE" >&2
    exit 1
    ;;
esac

if [ ! -f "$SRC_BIN" ]; then
  echo "expected binary not found: $SRC_BIN" >&2
  exit 1
fi

BUNDLE_ROOT="$ROOT/target/bundle/$APP_NAME.app"
rm -rf "$BUNDLE_ROOT"
mkdir -p "$BUNDLE_ROOT/Contents/MacOS"

cp "$SRC_BIN" "$BUNDLE_ROOT/Contents/MacOS/$BIN_NAME"

cat > "$BUNDLE_ROOT/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>                    <string>${APP_NAME}</string>
  <key>CFBundleIdentifier</key>              <string>${BUNDLE_ID}</string>
  <key>CFBundleExecutable</key>              <string>${BIN_NAME}</string>
  <key>CFBundleVersion</key>                 <string>1</string>
  <key>CFBundleShortVersionString</key>      <string>1.0</string>
  <key>CFBundlePackageType</key>             <string>APPL</string>
  <key>CFBundleInfoDictionaryVersion</key>   <string>6.0</string>
  <key>LSMinimumSystemVersion</key>          <string>13.0</string>
  <key>NSHighResolutionCapable</key>         <true/>
</dict>
</plist>
PLIST

# Don't re-sign. The Rust toolchain emits a linker-signed binary by default,
# which TCC accepts together with the bundle's CFBundleIdentifier as identity.
# `codesign -f -s - --deep` strips the linker-signed flag and creates an empty
# resource seal that some macOS versions treat as broken — exactly what crowd-cowork
# avoids by skipping post-build signing for dev bundles.

echo
echo "Bundle:  $BUNDLE_ROOT"
echo "BundleID: $BUNDLE_ID"
echo
echo "Grant Accessibility once:"
echo "  open \"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility\""
echo "  then drag $BUNDLE_ROOT into the list and toggle ON."
echo
echo "Run:"
echo "  \"$BUNDLE_ROOT/Contents/MacOS/$BIN_NAME\" \"your task here\""
