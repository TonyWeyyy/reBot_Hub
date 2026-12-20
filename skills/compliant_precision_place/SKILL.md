---
name: compliant_precision_place
title: GMO-OSC 接触柔顺轻放（防磕碰）
category: 抓取搬运
description: 持物状态下开启力控柔顺下降，通过 GMO 外力观测器感知接触桌面瞬间自动停靠松爪，避免硬碰撞桌面或损坏器皿。
triggers: ["柔顺轻放", "轻放下来", "力控放置", "慢慢放下", "compliant place", "soft place"]
risk_tier: L3_CONTACT_OR_CALIB
---

# GMO-OSC 接触柔顺轻放（防磕碰）

1. 开启 L0 CBF-QP 安全护栏；
2. 执行 `force.compliant_place` 沿 Z 轴低刚度缓降，接触桌面触发力矩阈值自动停止；
3. 张开夹爪并平滑抬回准备位。
