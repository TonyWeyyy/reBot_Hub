---
name: track_moving_target_6d
title: 动态目标 6D 位姿追踪（ESKF）
category: 感知巡检
description: 通过开放词表 VLM 与 6D ESKF 恒速卡尔曼滤波持续锁定目标位置并实时预计算 IK 可达抓姿候选。
triggers: ["持续追踪", "跟踪目标", "动态追踪", "6d追踪", "track target", "eskf"]
risk_tier: L0_READONLY
---

# 动态目标 6D 位姿追踪（ESKF）

1. 调用 `perception.detect_open_vocab` 定位指定目标；
2. 调用 `perception.track_6d_eskf` 进行 SE(3) 滤波与速度估计；
3. 调用 `grasp.plan_candidates` 预先生成最新 6-DoF IK 可达抓取候选集（只规划不动臂）。
