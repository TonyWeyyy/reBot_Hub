---
name: fragile_gentle_pick_place
title: 易碎物极轻触觉抓放（L1/L2）
category: 抓取搬运
description: 针对纸杯、鸡蛋、草莓、玻璃器皿等极易碎物体，启用 L1_ultra_fragile 超轻柔触觉门槛、低速运行与 GMO-OSC 接触柔顺轻放。
triggers: ["易碎", "鸡蛋", "豆腐", "草莓", "纸杯", "玻璃", "极轻抓", "fragile", "gentle"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 易碎物极轻触觉抓放（L1/L2）

0. 先张爪并调用 `teleop.move_ready(settle_s=0.4)` 回到桌面观察 HOME 位；
1. 识别目标物体并开启 L0 CBF-QP 避障；
2. 规划无碰撞侧抓/顶抓姿态；
3. 以 `L1_ultra_fragile` 超轻触觉档位与 `0.25 rad/s` 低速微试抬防捏碎；
4. 通过 `force.compliant_place` 触桌面瞬间卸力柔顺轻放，开爪退回准备位。

## v2.0 更新说明

对齐 V13.1 指尖触觉区几何，禁止自动填写/持久化目标标签，默认开启 CBF 避障与预演确认。
