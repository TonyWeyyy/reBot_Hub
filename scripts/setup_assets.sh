#!/usr/bin/env bash
set -euo pipefail

# Read-only symlink hub initializer for ReBot Hub.
# Never modifies any sibling repository under /home/tony/wey/rebot_developer.

ASSETS_ROOT="${REBOT_ASSETS_ROOT:-/home/tony/wey/rebot_assets}"
DEV_ROOT="${REBOT_DEV_ROOT:-/home/tony/wey/rebot_developer}"

echo "[setup_assets] Initializing asset hub at: ${ASSETS_ROOT}"
mkdir -p \
  "${ASSETS_ROOT}/models/vlm" \
  "${ASSETS_ROOT}/models/vision" \
  "${ASSETS_ROOT}/models/policies" \
  "${ASSETS_ROOT}/robot_assets/urdf" \
  "${ASSETS_ROOT}/robot_assets/mjcf" \
  "${ASSETS_ROOT}/robot_assets/meshes" \
  "${ASSETS_ROOT}/robot_assets/cad" \
  "${ASSETS_ROOT}/robot_assets/compiled" \
  "${ASSETS_ROOT}/calibrations/b601_rs_primary" \
  "${ASSETS_ROOT}/calibrations/cameras" \
  "${ASSETS_ROOT}/datasets/canonical" \
  "${ASSETS_ROOT}/datasets/lerobot" \
  "${ASSETS_ROOT}/recordings" \
  "${ASSETS_ROOT}/wheels" \
  "${ASSETS_ROOT}/udev"

link_if_exists() {
  local src="$1"
  local dst="$2"
  if [[ -e "${src}" ]]; then
    ln -sfn "${src}" "${dst}"
    echo "  [LINK] ${dst} -> ${src}"
  else
    echo "  [SKIP] missing source: ${src}"
  fi
}

# Hardware wheels & udev rules (Gemini 305 + RobStride motorbridge)
CV_RS="${DEV_ROOT}/rebot_CV_control/rebot_B601_rs_palm_follow_grasp"
link_if_exists "${CV_RS}/third_party/wheels/motorbridge-0.5.5-cp310-cp310-manylinux_2_17_x86_64.whl" \
  "${ASSETS_ROOT}/wheels/motorbridge-0.5.5-cp310-cp310-manylinux_2_17_x86_64.whl"
link_if_exists "${CV_RS}/third_party/wheels/pyorbbecsdk2-2.1.2-cp310-cp310-manylinux_2_27_x86_64.whl" \
  "${ASSETS_ROOT}/wheels/pyorbbecsdk2-2.1.2-cp310-cp310-manylinux_2_27_x86_64.whl"
link_if_exists "${CV_RS}/third_party/udev/99-obsensor-libusb.rules" \
  "${ASSETS_ROOT}/udev/99-obsensor-libusb.rules"

# Authoritative B601-RS URDFs, CAD, and MuJoCo MJCF assets
link_if_exists "${CV_RS}/urdf/Rebot_B601_RS/urdf/ReBot_Arm_RS.urdf" \
  "${ASSETS_ROOT}/robot_assets/urdf/ReBot_Arm_RS_rigid.urdf"
link_if_exists "${CV_RS}/urdf/Rebot_B601_RS/urdf/ReBot_Arm_RS_soft_gripper_cam.urdf" \
  "${ASSETS_ROOT}/robot_assets/urdf/ReBot_Arm_RS_soft_gemini305.urdf"
link_if_exists "${CV_RS}/urdf/Rebot_B601_RS/meshes" \
  "${ASSETS_ROOT}/robot_assets/meshes/rebot_rs_urdf_meshes"
link_if_exists "${CV_RS}/urdf/相机壳3.0.3MF" \
  "${ASSETS_ROOT}/robot_assets/cad/gemini305_case_v3.3mf"
link_if_exists "${CV_RS}/urdf/Soft_Gripper_Finger.step" \
  "${ASSETS_ROOT}/robot_assets/cad/Soft_Gripper_Finger.step"
link_if_exists "${CV_RS}/urdf/Soft_Gripper_Mount.step" \
  "${ASSETS_ROOT}/robot_assets/cad/Soft_Gripper_Mount.step"

DT_MJCF="${DEV_ROOT}/ReBot_Arm_DigitalTwin_RS/rebotarm_ros2_RS/src/rebotarm_mujoco_rs/models"
link_if_exists "${DT_MJCF}/rs_arm.xml" "${ASSETS_ROOT}/robot_assets/mjcf/rs_arm_base.xml"
link_if_exists "${DT_MJCF}/meshes" "${ASSETS_ROOT}/robot_assets/mjcf/meshes"

# Vision & VLM weights (read-only symlinks)
link_if_exists "${DEV_ROOT}/rebot_grasp/models/yoloe-26l-seg.pt" \
  "${ASSETS_ROOT}/models/vision/yoloe-26l-seg.pt"
link_if_exists "${DEV_ROOT}/wrc/models/mobileclip2_b.ts" \
  "${ASSETS_ROOT}/models/vision/mobileclip2_b.ts"
link_if_exists "${DEV_ROOT}/rebot_grasp/sdk/anygrasp_sdk" \
  "${ASSETS_ROOT}/models/vision/anygrasp_sdk"
link_if_exists "${CV_RS}/config/hand_landmarker.task" \
  "${ASSETS_ROOT}/models/vision/hand_landmarker.task"
link_if_exists "${HOME}/.cache/huggingface/hub" \
  "${ASSETS_ROOT}/models/vlm/hf_hub_cache"

# Seed reference calibrations (read-only links under reference/)
mkdir -p "${ASSETS_ROOT}/calibrations/reference"
link_if_exists "${DEV_ROOT}/rebot_grasp/config/calibration/orbbec_gemini2" \
  "${ASSETS_ROOT}/calibrations/reference/orbbec_gemini2"
link_if_exists "${CV_RS}/config/hand_eye_calibration.json" \
  "${ASSETS_ROOT}/calibrations/reference/gemini305_hand_eye_nominal.json"
link_if_exists "${CV_RS}/config/joint_offset.json" \
  "${ASSETS_ROOT}/calibrations/reference/joint_offset.json"
link_if_exists "${CV_RS}/config/home_pose.json" \
  "${ASSETS_ROOT}/calibrations/reference/home_pose.json"

echo "[setup_assets] Done. Asset hub ready at ${ASSETS_ROOT}"
