#!/usr/bin/env bash
set -euo pipefail

# Build ReBot Mobile Companion web bundle and package standalone Android APK via Capacitor + Gradle.
# Keeps 100% iOS compatibility (`npx cap add ios` on macOS).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APPS_DIR="${HUB_ROOT}/apps"
MOBILE_DIR="${APPS_DIR}/mobile-capacitor"

if [ -x "${HOME}/.local/jdk-21/bin/java" ]; then
  export JAVA_HOME="${HOME}/.local/jdk-21"
  export PATH="${JAVA_HOME}/bin:${PATH}"
fi
if [ -d "${HOME}/Android/Sdk" ]; then
  export ANDROID_HOME="${HOME}/Android/Sdk"
  export ANDROID_SDK_ROOT="${HOME}/Android/Sdk"
  export PATH="${ANDROID_HOME}/cmdline-tools/latest/bin:${ANDROID_HOME}/platform-tools:${PATH}"
fi

echo "[1/4] Building @rebot/mobile production bundle..."
cd "${APPS_DIR}"
npm --workspace @rebot/mobile run build

if [ -z "${ANDROID_HOME:-}" ] || [ ! -d "${ANDROID_HOME}" ]; then
  echo "[INFO] Mobile web/PWA bundle built at: ${MOBILE_DIR}/dist"
  echo "[INFO] ANDROID_HOME not found; skipping native APK packaging."
  exit 0
fi

echo "[2/4] Syncing Capacitor Android project..."
cd "${MOBILE_DIR}"
npx cap sync android

echo "[3/4] Assembling standalone Android APK via Gradle..."
(cd android && ./gradlew assembleDebug)

echo "[4/4] Publishing ReBot-Mobile.apk for Gateway /downloads/ReBot-Mobile.apk..."
mkdir -p "${MOBILE_DIR}/releases"
cp -f "${MOBILE_DIR}/android/app/build/outputs/apk/debug/app-debug.apk" "${MOBILE_DIR}/releases/ReBot-Mobile.apk"
ls -lh "${MOBILE_DIR}/releases/ReBot-Mobile.apk"
echo "[OK] APK ready at ${MOBILE_DIR}/releases/ReBot-Mobile.apk"
