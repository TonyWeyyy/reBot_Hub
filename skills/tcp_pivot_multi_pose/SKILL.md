---
name: tcp_pivot_multi_pose
title: TCP 定点多姿态环绕（PolicyIK）
category: 力控作业
description: 保持末端夹爪闭合与 TCP（或虚拟工具尖端）空间定点不动，连续循环执行全姿态综合巡游（螺旋变径锥面、左右开弓大扭转、四叶星形多瓣、8字立体摆动、多姿态平滑漫游），并支持 Space 原地暂停/继续与 Esc/按钮平滑回正停止。
triggers: ["TCP定点环绕", "TCP定点多姿态", "定点环绕", "定点多姿态运动", "围绕TCP旋转", "tcp pivot", "tcp orbit"]
risk_tier: L2_REAL_MOTION
---

# TCP 定点多姿态环绕（PolicyIK）

1. 平滑移动至就绪位（`teleop.move_ready`），同时将夹爪平滑闭合到标定全闭位（`end_effector.closed_deg`），避开零位托架奇异姿态；
2. 切换到 L0 200 Hz 闭环 `ControlMode.TCP_PIVOT`（默认锁定软指尖最前端 `+28.6 mm`，支持实时切换抓取中心/外延工具及 X/Y/Z 毫米级偏置，支持统一比例限速、追踪滞后降速与实测 TCP 位置闭环纠偏），以 **全姿态综合巡游 (`multi_pose_medley`)** 持续循环；
3. 自动打开 3D 数字孪生工作台展示锚点/实测 TCP 轨迹与实时调参面板，并将 10s 聚合精度指标与 50 Hz CSV 轨迹自动写入 `hub_log` 会话目录；
4. 全程支持用户控制：按 **Space**（或点击暂停/继续按钮）原地平滑暂停与恢复，按 **Esc**（或点击平滑回正停止按钮）沿定点平滑回正至初始锚点姿态后停止，且停止后夹爪保持闭合。

## v2.0 更新说明

支持 Agent 3 步引导（开启自由拖动 → 锁定 TCP 锚点与可达性预检 → 原地启动环绕），默认 `soft_fingertip` 与 `move_to_home=false`。
