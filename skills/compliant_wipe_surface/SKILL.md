---
name: compliant_wipe_surface
title: GMO-OSC 桌面恒力擦拭
category: 力控作业
description: 使用无力传感器广义动量观测器（GMO）与操作空间混合阻抗控制（OSC）对指定桌面区域执行恒定法向力往复擦拭。
triggers: ["擦拭", "擦桌子", "擦桌面", "清洁桌面", "wipe", "clean table", "恒力擦拭"]
risk_tier: L3_CONTACT_OR_CALIB
---

# GMO-OSC 恒力擦拭 Skill

1. 移动至准备位 `teleop.move_ready`；
2. 启用 `force.constant_force_wipe` 在目标平面施加 4 N 法向恒力执行往复擦拭；
3. 完成后平滑返回准备位。
