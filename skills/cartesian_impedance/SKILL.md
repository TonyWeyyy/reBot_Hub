---
name: cartesian_impedance
title: 笛卡尔阻尼重力补偿与阻抗控制（QQ弹弹）
category: 力控柔顺
description: 开启 6-DoF 笛卡尔阻尼重力补偿或欠阻尼笛卡尔阻抗模式，支持单手平滑拖臂悬停以及轻推让位、松手 Q 弹回位的柔顺交互体验。
triggers: ["笛卡尔阻抗", "阻抗控制", "QQ弹弹", "开启阻抗", "阻尼重力补偿", "笛卡尔阻尼重力补偿", "柔顺阻抗", "cartesian impedance", "damped gravity"]
risk_tier: L2_REAL_MOTION
---

# 笛卡尔阻尼重力补偿与阻抗控制（QQ弹弹）

1. `force.cartesian_impedance`：默认 `move_to_home: true`，先以余弦加减速（≤ 0.30 rad/s）平滑回到配置档 HOME 位姿并确认到位，再将 HOME 末端位姿设为主动平衡点，启用经动力学辨识校准的重力补偿 + 6-DoF 笛卡尔空间刚度/阻尼控制（默认 `bouncy_qq` 欠阻尼弹性预设，可在线切换至 `damped_float` 笛卡尔阻尼重力补偿悬停）。回 HOME 失败（急停/未到位）时不会进入阻抗模式，机械臂保持重力补偿锁紧；设 `move_to_home: false` 则以当前位姿为平衡点。
