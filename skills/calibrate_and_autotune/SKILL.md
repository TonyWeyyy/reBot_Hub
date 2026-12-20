---
name: calibrate_and_autotune
title: 体检与 MIT kp/kd 自动调参
category: 标定运维
description: 先运行工作站全量体检 doctor，再在选定后端执行四阶段安全闭环 MIT kp/kd 自动整定并自动回滚保护。
triggers: ["自动调参", "调参", "整定", "体检", "autotune", "kp", "kd", "doctor"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 体检与 MIT 自动调参 Skill

1. 运行 `calibration.doctor` 验证 CAN0、udev、环境隔离；
2. 运行 `calibration.mit_gain_autotuner` 按目标风格合成 `kp` / `kd_near` / `kd_far`。
