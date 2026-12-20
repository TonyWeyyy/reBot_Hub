#!/usr/bin/env bash
set -euo pipefail

# Disable built-in USB Audio (microphone & speaker) on the two 1080P USB Cameras (VID 2bdf, PIDs 0289 & 0296)
# while keeping their V4L2 video capture streams (/dev/cam_front & /dev/cam_side) 100% untouched.

# 1. Immediately disable in current PulseAudio / PipeWire session
if command -v pactl >/dev/null 2>&1; then
  while read -r _ card _; do
    case "${card}" in
      *1080P_USB_Camera*)
        echo "Turning off PulseAudio card: ${card}"
        pactl set-card-profile "${card}" off || true
        ;;
    esac
  done < <(LANG=C pactl list cards short 2>/dev/null || true)
fi

# 2. Optionally install persistent udev rule so PulseAudio/PipeWire ignores webcam audio across reboots
if [ "${1:-}" = "--persist" ]; then
  RULE_FILE="/etc/udev/rules.d/99-disable-usb-cam-audio.rules"
  cat <<'EOF' | sudo tee "${RULE_FILE}" >/dev/null
# Ignore noisy built-in USB Audio on 1080P USB Cameras (VID 2bdf, PIDs 0289 & 0296)
# Video (/dev/video*, /dev/cam_front, /dev/cam_side) remains completely unaffected.
SUBSYSTEM=="sound", ATTRS{idVendor}=="2bdf", ATTRS{idProduct}=="0289", ENV{PULSE_IGNORE}="1", ENV{ACP_IGNORE}="1"
SUBSYSTEM=="sound", ATTRS{idVendor}=="2bdf", ATTRS{idProduct}=="0296", ENV{PULSE_IGNORE}="1", ENV{ACP_IGNORE}="1"
EOF
  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=sound
  echo "[OK] Installed persistent udev rule: ${RULE_FILE}"
else
  echo "[OK] Disabled 1080P USB Camera audio for current session."
  echo "     To make this permanent across reboots, run:"
  echo "     bash scripts/disable_usb_camera_audio.sh --persist"
fi
