---
name: collision_safe_inspection_sweep
title: 防碰撞柔顺巡检（GMO 碰撞回弹）
category: 力控作业
description: 开启 L0 CBF-QP 与 GMO 碰撞检测，按多视点柔顺移动腕部相机巡检桌面盲区，遇外力即时回弹保护并更新 6D 物体状态。
triggers: ["柔顺巡检", "防碰撞巡检", "多视角巡检", "巡检盲区", "inspection sweep", "collision safe"]
risk_tier: L2_REAL_MOTION
---

# 防碰撞柔顺巡检（GMO 碰撞回弹）

1. 移动至准备位并开启 CBF-QP 避障护栏；
2. 通过 `force.collision_reflex_move` 依次巡检左侧与右侧视点（遇外力 > 3.0 Nm 即刻回弹）；
3. 触发 3D 目标检测与 ESKF 6D 位姿更新，最后回到准备位。
