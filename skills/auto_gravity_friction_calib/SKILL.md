---
name: auto_gravity_friction_calib
title: 自动重力与双向摩擦辨识
category: 标定运维
description: 从当前姿态（含零位）平滑抬臂进入安全空间，自动缓速（≤0.28 rad/s）双向往返遍历 16 个无奇异 FK 预检多姿态执行动静分离激励辨识，求解 10 维全臂静态重力基底模型（或回退逐轴比例）及库仑/粘性摩擦参数并热生效保存。
triggers: ["重力补偿", "下坠", "参数辨识", "重新标定重力", "动力学参数", "重力辨识", "重力标定", "摩擦力辨识", "摩擦辨识", "动力学辨识", "重力与摩擦", "辨识重力", "辨识摩擦", "gravity calib", "friction calib", "sysid"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 自动重力与双向摩擦辨识 Skill

1. `teleop.move_ready`：从当前姿态（含机械零位）平滑抬升到安全桌面观察姿态；
2. `calibration.auto_gravity_friction`：自动以 ≤0.28 rad/s 双向往返遍历 16 个无奇异 FK 预检全工作区姿态（到位且速度收敛后稳态采样，`τ̄=(τ⁺+τ⁻)/2` 抵消静摩擦），经 5 折交叉验证门控拟合 10 维全臂静态重力基底增量与摩擦参数，写入逐姿态诊断并热生效持久化。
