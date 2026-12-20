#!/usr/bin/env bash
set -euo pipefail

# Register "ReBot Hub Studio" as a native Ubuntu Desktop Application in ~/.local/share/applications/
# Installs unified Obsidian-Ink Sparkles icon (matching the in-app topbar logo) across hicolor sizes
# and refreshes Ubuntu GNOME desktop/icon caches.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_DIR="${HOME}/.local/share/applications"
HICOLOR_DIR="${HOME}/.local/share/icons/hicolor"
DESKTOP_FILE="${APP_DIR}/rebot-hub-studio.desktop"
DESKTOP_FILE_REAL="${APP_DIR}/rebot-hub-studio-real.desktop"
ICONS_SRC="${HUB_ROOT}/apps/desktop-tauri/icons"
ICON_PATH="${ICONS_SRC}/rebot-hub-512.png"

if [ ! -f "${ICON_PATH}" ]; then
  ICON_PATH="${ICONS_SRC}/rebot-hub.svg"
fi

mkdir -p "${APP_DIR}"

for sz in 32 64 128 256 512; do
  if [ -f "${ICONS_SRC}/rebot-hub-${sz}.png" ]; then
    mkdir -p "${HICOLOR_DIR}/${sz}x${sz}/apps"
    cp -f "${ICONS_SRC}/rebot-hub-${sz}.png" "${HICOLOR_DIR}/${sz}x${sz}/apps/rebot-hub-studio.png"
  fi
done
if [ -f "${ICONS_SRC}/rebot-hub.svg" ]; then
  mkdir -p "${HICOLOR_DIR}/scalable/apps"
  cp -f "${ICONS_SRC}/rebot-hub.svg" "${HICOLOR_DIR}/scalable/apps/rebot-hub-studio.svg"
fi

cat > "${DESKTOP_FILE}" << EOF
[Desktop Entry]
Type=Application
Name=ReBot Hub Studio (Sim)
GenericName=B601-RS Embodied AI Platform (MuJoCo Sim)
Comment=Native Desktop Studio for Seeed reBot Arm B601-RS — MuJoCo Simulation Mode
Exec=${HUB_ROOT}/.envs/hub/bin/rebot desktop --backend mujoco --port 8080
Path=${HUB_ROOT}
Icon=${ICON_PATH}
Terminal=false
Categories=Science;Robotics;Development;
StartupNotify=true
StartupWMClass=rebot-hub-studio
EOF

cat > "${DESKTOP_FILE_REAL}" << EOF
[Desktop Entry]
Type=Application
Name=ReBot Hub Studio (Real B601-RS)
GenericName=B601-RS Embodied AI Platform (Real 48V Hardware)
Comment=Native Desktop Studio for Seeed reBot Arm B601-RS — Real CAN0 + Real RGB-D/UVC Hardware Mode
Exec=${HUB_ROOT}/.envs/hub/bin/rebot desktop --backend real --real-sensors --port 8080
Path=${HUB_ROOT}
Icon=${ICON_PATH}
Terminal=false
Categories=Science;Robotics;Development;
StartupNotify=true
StartupWMClass=rebot-hub-studio
EOF

chmod +x "${DESKTOP_FILE}" "${DESKTOP_FILE_REAL}"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APP_DIR}" 2>/dev/null || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "${HICOLOR_DIR}" 2>/dev/null || true
fi

echo "[OK] Installed Ubuntu desktop application launchers & icons:"
echo "  Sim:  ${DESKTOP_FILE}"
echo "  Real: ${DESKTOP_FILE_REAL}"
echo "  Icon: ${ICON_PATH}"
