#!/usr/bin/env bash
set -euo pipefail

# Build 100% standalone project-local uv virtual environments (.envs/rt and .envs/hub).
# Zero reliance on any global Conda environment; strips /opt/ros pollution automatically.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ASSETS_ROOT="${REBOT_ASSETS_ROOT:-/home/tony/wey/rebot_assets}"

# Strip /opt/ros from PYTHONPATH and LD_LIBRARY_PATH to prevent Pinocchio ABI segfaults
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$(echo "${PYTHONPATH}" | tr ':' '\n' | grep -v '/opt/ros' | paste -sd: || true)"
fi
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/opt/ros' | paste -sd: || true)"
fi
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL || true

if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] uv is not installed. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

PY310_BIN="/usr/bin/python3.10"
if [[ ! -x "${PY310_BIN}" ]]; then
  PY310_BIN="3.10"
fi

echo "[setup_envs] Using base Python: ${PY310_BIN}"
mkdir -p "${HUB_ROOT}/.envs"

# ── 1. Zero-AI hard real-time L0 environment (.envs/rt) ───────────────────
RT_ENV="${HUB_ROOT}/.envs/rt"
echo "[setup_envs] Creating/updating .envs/rt (zero-AI pure numeric RT env)..."
uv venv --python "${PY310_BIN}" --seed --allow-existing "${RT_ENV}"

uv pip install --python "${RT_ENV}/bin/python" \
  "numpy>=2.0,<2.4" \
  "scipy>=1.11" \
  "pyyaml>=6.0" \
  "pydantic>=2.6" \
  "pin>=3.0" \
  "evdev>=1.7" \
  "pyserial>=3.5" \
  "osqp>=0.6.7" \
  "mujoco>=3.2" \
  "pytest>=8.0"

MB_WHL="${ASSETS_ROOT}/wheels/motorbridge-0.5.5-cp310-cp310-manylinux_2_17_x86_64.whl"
if [[ -e "${MB_WHL}" ]]; then
  uv pip install --python "${RT_ENV}/bin/python" "${MB_WHL}"
else
  uv pip install --python "${RT_ENV}/bin/python" "motorbridge>=0.5.5" || echo "[WARN] motorbridge wheel install skipped"
fi

uv pip install --python "${RT_ENV}/bin/python" --no-deps \
  -e "${HUB_ROOT}/packages/rebot_contracts" \
  -e "${HUB_ROOT}/packages/rebot_rt_daemon"

# ── 2. Core Hub environment (.envs/hub) ───────────────────────────────────
HUB_ENV="${HUB_ROOT}/.envs/hub"
echo "[setup_envs] Creating/updating .envs/hub (core platform env)..."
uv venv --python "${PY310_BIN}" --seed --allow-existing "${HUB_ENV}"

uv pip install --python "${HUB_ENV}/bin/python" \
  "numpy>=2.0,<2.4" \
  "scipy>=1.11" \
  "pyyaml>=6.0" \
  "pydantic>=2.6" \
  "pin>=3.0" \
  "mujoco>=3.2" \
  "trimesh>=4.4" \
  "opencv-python-headless>=4.9" \
  "msgpack>=1.0" \
  "typer>=0.12" \
  "rich>=13.7" \
  "evdev>=1.7" \
  "pyserial>=3.5" \
  "pyrealsense2>=2.55,<3" \
  "osqp>=0.6.7" \
  "pytest>=8.0" \
  "fastapi>=0.115" \
  "uvicorn[standard]>=0.32" \
  "httpx>=0.27" \
  "python-multipart>=0.0.12" \
  "mcp>=1.3" \
  "mcap>=1.2" \
  "pillow>=10.4" \
  "segno>=1.6" \
  "openai>=1.55" \
  "google-genai>=1.0"

ORBBEC_WHL="${ASSETS_ROOT}/wheels/pyorbbecsdk2-2.1.2-cp310-cp310-manylinux_2_27_x86_64.whl"
if [[ -e "${ORBBEC_WHL}" ]]; then
  uv pip install --python "${HUB_ENV}/bin/python" "${ORBBEC_WHL}"
else
  uv pip install --python "${HUB_ENV}/bin/python" "pyorbbecsdk2>=2.1.0" || echo "[WARN] pyorbbecsdk2 install skipped"
fi
if [[ -e "${MB_WHL}" ]]; then
  uv pip install --python "${HUB_ENV}/bin/python" "${MB_WHL}"
fi

uv pip install --python "${HUB_ENV}/bin/python" --no-deps \
  -e "${HUB_ROOT}/packages/rebot_contracts" \
  -e "${HUB_ROOT}/packages/rebot_urdf_studio" \
  -e "${HUB_ROOT}/packages/rebot_rt_daemon" \
  -e "${HUB_ROOT}/packages/rebot_sensor_daemon" \
  -e "${HUB_ROOT}/packages/rebot_core" \
  -e "${HUB_ROOT}/packages/rebot_voice" \
  -e "${HUB_ROOT}/packages/rebot_mlops" \
  -e "${HUB_ROOT}/packages/rebot_rl" \
  -e "${HUB_ROOT}/packages/rebot_agent" \
  -e "${HUB_ROOT}/packages/rebot_gateway" \
  -e "${HUB_ROOT}/plugins/calibration" \
  -e "${HUB_ROOT}/plugins/perception" \
  -e "${HUB_ROOT}/plugins/grasp" \
  -e "${HUB_ROOT}/plugins/force_control" \
  -e "${HUB_ROOT}/plugins/teleop"

# Install convenience 'rebot' launcher wrapper that always strips /opt/ros
cat > "${HUB_ENV}/bin/rebot" << 'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
if [[ -n "${PYTHONPATH:-}" ]]; then
  export PYTHONPATH="$(echo "${PYTHONPATH}" | tr ':' '\n' | grep -v '/opt/ros' | paste -sd: || true)"
fi
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="$(echo "${LD_LIBRARY_PATH}" | tr ':' '\n' | grep -v '/opt/ros' | paste -sd: || true)"
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
exec "${SCRIPT_DIR}/python" "${HUB_ROOT}/scripts/rebot_cli.py" "$@"
WRAPPER
chmod +x "${HUB_ENV}/bin/rebot"

echo "[setup_envs] Done. Standalone environments ready:"
echo "  RT  env: ${RT_ENV}"
echo "  HUB env: ${HUB_ENV}"
