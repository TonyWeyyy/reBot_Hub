---
name: digital_twin_teleop_v15
title: 双向 3D 数字孪生控制（mujoco_teleop_v15）
category: 视觉遥操
description: 开启源于 mujoco_teleop_v15.py 的双向数字孪生遥操作控制台，支持在 3D 视口用关节滑块或 3D IK 目标球控制 B601-RS 机械臂（<=8° 对齐保护）。
triggers: ["数字孪生控制", "数字孪生遥操", "孪生控制机械臂", "mujoco控制", "digital twin control", "digital twin teleop"]
risk_tier: L2_REAL_MOTION
---

# 双向 3D 数字孪生控制（mujoco_teleop_v15）

1. 调用 `perception.detect_scene` 刷新数字孪生工作空间物体与环境观测；
2. 调用 `teleop.digital_twin_v15` 打开安全待命的双向 3D 数字孪生控制台（<=8° 对齐门禁、5–60°/s 限速与看门狗保护）。

## v2.0 更新说明

修复 `TwinHold` 获租约后 `_last_sf` 缓存致死 Bug #1 与 20 ms 持锁碰撞扫描 Bug #2；修复收纳零位微步擦边；升级双模式（预演执行 + `arm_live` 实时联动 + 顶部红条 `Space/Esc` + 姿态锁定 + 一键抬至工作位 + 打开夹爪）。
