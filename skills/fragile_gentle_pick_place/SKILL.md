---
name: fragile_gentle_pick_place
title: 易碎物极轻触觉抓放（L1/L2）
category: 抓取搬运
description: 针对纸杯、鸡蛋、草莓、玻璃器皿等极易碎物体，采用 AUTO 探测与 L1 安全上限、低速运行与 GMO-OSC 接触柔顺轻放。
triggers: ["易碎", "鸡蛋", "豆腐", "草莓", "纸杯", "玻璃", "极轻抓", "fragile", "gentle"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 易碎物极轻触觉抓放（L1/L2）

0. 先张爪并调用 `teleop.move_ready(settle_s=0.4)` 回到桌面观察 HOME 位；
1. 识别目标物体并开启 L0 CBF-QP 避障；
2. 规划无碰撞侧抓/顶抓姿态；
3. 设置 `force_tier=auto` 和 `fragility_score=5`，由 L1 限制探测和持物力度，试抬速度上限为 `0.25 rad/s`；
4. 通过 `force.compliant_place` 触桌面瞬间卸力柔顺轻放，开爪退回准备位。

## v2.0 更新说明

对齐 V13.1 指尖触觉区几何，禁止自动填写/持久化目标标签，默认开启 CBF 避障与预演确认。

## 薄壁物体

若出现屈曲提示，控制器会微松并降低力度上限。不要通过滑块加力越过上限。反复限压、偏心或无法稳定持物时，停止本次抓取，检查接触点和物体是否变形。
