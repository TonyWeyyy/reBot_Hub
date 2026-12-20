---
name: ready_observe_pose
title: 一键观测准备位（抬臂开爪）
category: 安全动作
description: 先安全张开平行夹爪，平滑抬臂至最佳桌面观测准备姿态，并立刻刷新一次桌面 3D 场景检测结果。
triggers: ["观测准备位", "抬臂准备", "回准备位", "ready pose", "observe pose"]
risk_tier: L2_REAL_MOTION
---

# 一键观测准备位（抬臂开爪）

1. 调用 `teleop.gripper_set` 张开夹爪；
2. 调用 `teleop.move_ready` 平滑移动至校准后的观测准备位；
3. 调用 `perception.detect_scene` 刷新桌面目标列表。
