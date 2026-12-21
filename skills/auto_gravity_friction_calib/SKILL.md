---
name: auto_gravity_friction_calib
title: 自动重力与双向摩擦辨识
category: 标定运维
description: 双向重力与摩擦辨识。真机须先完成当前装配的离线停止预测与现场验收。
triggers: ["重力补偿", "下坠", "参数辨识", "重新标定重力", "动力学参数", "重力辨识", "重力标定", "摩擦力辨识", "摩擦辨识", "动力学辨识", "重力与摩擦", "辨识重力", "辨识摩擦", "gravity calib", "friction calib", "sysid"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 自动重力与双向摩擦辨识 Skill

1. `teleop.move_ready`：从当前姿态（含机械零位）平滑抬升到安全桌面观察姿态；
2. `calibration.auto_gravity_friction`：以不超过 0.28 rad/s 双向遍历默认 40 个姿态，完成辨识与悬停验证后保存。保护触发即中止。真机需在引导标定中心完成当前预设的现场验收。
