---
name: palm_vision_tracking
title: 手掌视觉实时跟随（palm_follow_v14 + 3D孪生）
category: 视觉遥操
description: 启动源于 palm_follow_v14.py 的四层解耦视觉伺服（MediaPipe + 4层深度保护 + 世界系KF + PBVS + 捏合夹爪），并在左侧 3D 数字孪生同步实时跟随效果。
triggers: ["手掌跟随", "手掌追踪", "追踪手掌", "视觉追踪", "手掌视觉追踪", "palm follow", "palm tracking"]
risk_tier: L2_REAL_MOTION
---

# 手掌视觉实时跟随（palm_follow_v14）

1. 调用 `perception.detect_scene` 确认腕部 RGB-D (`wrist_rgbd`) 相机画面与标定状态；
2. 调用 `visual_servo.palm_follow_v14` 启动四层视觉伺服控制流，并在 3D 数字孪生视口实时渲染手掌位置与机械臂跟随动作。

## v2.1 更新说明

J7 跳变本地限幅隔离绝不触发全臂急停；`kd7>=1.8`、反馈超前 `<=22°`；使用硬件工作空间，须人工核对右侧墙面净空；默认臂速 `low`，新增 3 档夹爪速度（`slow 90 / medium 180 / fast 280 deg/s`）；Gemini 2 深度 `[0.15, 1.50]`；解冻重置 `OneEuro` 与 3 帧空间重捕获门控。
