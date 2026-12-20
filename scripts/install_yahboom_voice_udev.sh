#!/usr/bin/env bash
set -euo pipefail

# Install persistent udev symlink `/dev/myspeech` for Yahboom AI Voice Module (YB-MAE01-V1.0 · CI1302+STC8H)
# USB VID=1a86 PID=7522 — prevents ttyUSB numbering collisions with SEN0705 RS-485 tactile adapter!

RULE_FILE="/etc/udev/rules.d/99-yahboom-myspeech.rules"
RULE_CONTENT='KERNEL=="ttyUSB*", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7522", MODE:="0666", GROUP:="dialout", SYMLINK+="myspeech"'

echo "Installing Yahboom CI1302 udev rule to ${RULE_FILE}:"
echo "  ${RULE_CONTENT}"
echo "${RULE_CONTENT}" | sudo tee "${RULE_FILE}" >/dev/null
sudo udevadm control --reload-rules
sudo udevadm trigger

echo "[OK] Done! Unplug and replug the Yahboom Type-C cable (ensure slide switch is on the RIGHT / STC8 mode)."
echo "     Verify with: ls -l /dev/myspeech"
