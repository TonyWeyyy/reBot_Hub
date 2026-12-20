---
name: gravity_comp_test
title: 全自动重力补偿悬停自测
category: 标定运维
description: 平滑依次移动至 4 个代表性姿态（居中、前伸低展、高举收折、腕部侧倾），释放刚度前先执行保位实测力矩 vs 前馈力矩预检（输出 hold_vs_ff_err_nm 精确 Nm 偏差），再切入零刚度重力补偿悬停 3.5 秒，以 25 Hz 实时监测 6 轴下坠/上飘漂移与 TCP 垂直位移并内置提前锁回保护。
triggers: ["启动重力补偿测试", "重力补偿测试", "测试重力补偿", "测试是否还会下坠", "测试还会下坠", "测试下坠", "悬停自测", "验证重力补偿", "检查下坠", "还会不会下坠", "gravity comp test", "hover test"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 全自动重力补偿悬停自测 Skill

1. `teleop.move_ready`：从当前姿态平滑抬臂至桌面安全准备姿态；
2. `calibration.gravity_comp_test`：依次移动至 4 个代表性姿态，先在 `HOLD_GRAVITY` 静止采样对比「实测保位力矩 vs 模型前馈力矩」（`hold_vs_ff_err_nm` 预判上飘/下坠），再切入 `FREE_TEACH` 零刚度重力补偿悬停 3.5 秒，实时监测 6 轴漂移与 TCP 垂直位移，超安全阈值（8.0°）立即切回 `HOLD_GRAVITY` 防摔/防上飘保位并中止后续姿态。
