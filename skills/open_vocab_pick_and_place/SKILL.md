---
name: open_vocab_pick_and_place
title: 开放词表任意物体抓放（VLM 3D）
category: 抓取搬运
description: 调用多模态 VLM 开放词表 2D 框定位 + Gemini 305/2 米制深度反投影，完成未知类别物体的避障规划与视触觉闭环抓放。
triggers: ["开放词表", "任意物体", "找一下", "open vocab", "vlm 抓", "识别并抓取"]
risk_tier: L2_REAL_MOTION
---

# 开放词表任意物体抓放（VLM 3D）

0. 先张爪并调用 `teleop.move_ready(settle_s=0.4)` 回到桌面观察 HOME 位；
1. 调用 `perception.detect_open_vocab` 使用 Gemini 4 / DeepSeek / Kimi / Qwen3-VL 开放词表定位目标并反投影至 `base_link` 3D；
2. 调用 `perception.update_obstacles` 发布非目标障碍球至 L0 100 Hz CBF-QP；
3. 调用 `grasp.plan_candidates` 计算 6-DoF IK 抓姿；
4. 执行 `grasp.execute_pick` 与 `grasp.execute_place` 完成闭环抓放。

## v2.0 更新说明

对齐 V13.1 指尖触觉区几何，禁止自动填写/持久化目标标签，支持参数微调工具与打开夹爪按钮。
