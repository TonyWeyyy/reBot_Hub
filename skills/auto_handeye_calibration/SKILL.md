---
name: auto_handeye_calibration
title: 自动多视角 ArUco 手眼标定 (EIH / ETH)
category: 标定运维
description: 引导将 ArUco (DICT_4X4_50) 标定板放置于机械臂正前方约 40cm 桌面（或固定于夹爪末端），进行 FK 预检多视角扫拍，求解 EIH/ETH 标准 AX=XB 外参、6 维质量评判，并保存至跨项目共享手眼标定库。
triggers: ["手眼标定", "自动手眼", "眼在手上标定", "眼在手外标定", "眼在手上", "眼在手外", "标定相机", "相机标定", "handeye", "hand-eye", "eih", "eth"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 自动多视角 ArUco 手眼标定 Skill

1. `teleop.move_ready`：从当前姿态（含机械零位）平滑抬升至桌面俯视安全高度；
2. `calibration.auto_handeye`：按 EIH（标定板置于机械臂正前方约 40cm 桌面）或 ETH（标定板固定在夹爪末端）以当前可见姿态为锚点或安全观测位，经 FK 预检后走完 8 个非共面视角，实时标注 ArUco 并完成 AX=XB 求解、6 维评判与共享库热生效。
