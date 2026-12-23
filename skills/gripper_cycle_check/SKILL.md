---
name: gripper_cycle_check
title: 夹爪开合自检与触觉验证
category: 安全动作
description: 原地执行一次“全开 → 半闭合 → 全开”夹爪行程测试，验证 RS00 7号关节电机响应与双指 SEN0705 触觉底噪正常。
triggers: ["测试夹爪", "夹爪自检", "开合测试", "gripper check", "test gripper"]
risk_tier: L2_REAL_MOTION
---

# 夹爪开合自检与触觉验证

1. 调用 `teleop.gripper_set` 全开夹爪；
2. 调用 `teleop.gripper_set` 轻度闭合验证行程；
3. 调用 `teleop.gripper_set` 恢复全开待命。

## v2.0 更新说明

替换为 `calibration.gripper_tactile_self_check` 闭环自检（全开→半开→近闭合→复位全开），诊断误差/时延/峰值力矩/卡滞及 SEN0705 噪声/空程误触发，弹出 `GripperCheckCard`。
