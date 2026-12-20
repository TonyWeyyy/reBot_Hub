---
name: safe_handover_to_human
title: 人机柔顺递物（碰撞保护递送）
category: 力控作业
description: 抓取目标物体后，启用 GMO 碰撞回弹保护平稳递送至人手前方安全高度，柔和松爪交接后退回准备位。
triggers: ["递给我", "拿给我", "人机递物", "交给我", "handover", "pass me", "give me"]
risk_tier: L2_REAL_MOTION
---

# 人机柔顺递物（碰撞保护递送）

1. 识别目标物体并规划安全抓姿；
2. 视触觉闭环抓起目标；
3. 调用 `force.collision_reflex_move` 以低碰撞阈值（`2.6 Nm`）平稳前伸至递物点 `[0.32, 0.0, 0.28]`；
4. 张开夹爪交接给用户后回到准备位。
