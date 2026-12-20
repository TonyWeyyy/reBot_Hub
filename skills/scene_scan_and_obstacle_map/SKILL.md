---
name: scene_scan_and_obstacle_map
title: 全景桌面扫描与 3D 避障建模
category: 感知巡检
description: 移动至全景观测位，扫描桌面全部物体、运行 6D ESKF 滤波并生成 CBF-QP 3D 球体障碍场发布到 L0 实时核。
triggers: ["全景扫描", "障碍物建模", "更新障碍", "扫描桌面", "obstacle map", "scene scan"]
risk_tier: L1_SIM_OR_FILTER
---

# 全景桌面扫描与 3D 避障建模

1. 抬臂至观测准备位；
2. 调用 `perception.detect_scene` 识别全部桌面物体；
3. 调用 `perception.track_6d_eskf` 平滑 6D 位姿估计；
4. 调用 `perception.update_obstacles` 将 3D 避障场下发至 L0 100 Hz CBF-QP。
