---
name: preflight_safety_check
title: 上电开机前全链路安全自检
category: 标定运维
description: 每日开机必跑的一键安全检查流：执行工作站软硬件体检、开启 L0 CBF-QP 安全护栏、验证腕部相机画面并构建初始障碍场（不动臂）。
triggers: ["开机自检", "上电前检查", "安全自检", "preflight", "safety check"]
risk_tier: L1_SIM_OR_FILTER
---

# 上电开机前全链路安全自检

1. 调用 `calibration.doctor` 检查 SocketCAN、udev 触觉串口、ROS 隔离与 `.envs/rt` 零 AI 纯净度；
2. 调用 `force.cbf_filter_toggle` 启用 L0 100 Hz CBF-QP 避障护栏；
3. 调用 `perception.detect_scene` 与 `perception.update_obstacles` 验证深度相机在线并初始化桌面障碍场。
