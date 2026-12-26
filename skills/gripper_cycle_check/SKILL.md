---
name: gripper_cycle_check
title: 夹爪开合自检与触觉验证
category: 安全动作
description: 原地执行一次“全开 → 半开 → 近闭合 → 全开”夹爪行程测试，验证 RS00 7号关节电机响应与双指 SEN0705 触觉底噪正常。
triggers: ["测试夹爪", "夹爪自检", "开合测试", "gripper check", "test gripper"]
risk_tier: L2_REAL_MOTION
---

# 夹爪开合自检与触觉验证

1. 清空夹爪行程范围，先检查装配、急停和左右指连接。实机自检会驱动夹爪。
2. 运行 `calibration.gripper_tactile_self_check`，观察全开、半开、近闭合和复位过程中的位置误差、延迟及峰值力矩。
3. 查看双指有效采样率、阵列变化率、空载底噪和实时控制器状态。空载时阵列数值可以重复。若一侧掉线、配对异常或核验失效，停止抓取并重新核验。
