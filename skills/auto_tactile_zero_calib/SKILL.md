---
name: auto_tactile_zero_calib
title: 自动触觉空载归零标定
category: 标定运维
description: 先自动张开夹爪确保双指处于空载无接触状态，再对 SEN0705 双指 4x8 触觉阵列执行零偏归零与 L1-L6 力度分级标定。
triggers: ["触觉标定", "触觉归零", "标定触觉", "指垫归零", "tactile calib", "tactile zero"]
risk_tier: L1_SIM_OR_FILTER
---

# 自动触觉空载归零标定 Skill

1. `teleop.gripper_set`：张开夹爪确保空载；
2. `calibration.tactile_zero`：采集空载基底零偏并持久化 L1–L6 力度分级阈值。
