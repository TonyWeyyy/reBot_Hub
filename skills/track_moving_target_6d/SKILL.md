---
name: track_moving_target_6d
title: 动态目标 6D 位姿追踪（ESKF）
category: 感知巡检
description: 启动后台连续 6D ESKF 追踪会话（3D 最近邻 + 类别稳定匹配），实时估算速度与提前量预测点并在五联监控 2D RGB 与 3D 数字孪生叠加显示（纯只读感知规划，绝不动臂）。
triggers: ["持续追踪", "跟踪目标", "动态追踪", "6d追踪", "track target", "eskf"]
risk_tier: L0_READONLY
---

# 动态目标 6D 位姿追踪（ESKF）

## 这是干嘛用的
持续锁定移动中的桌面目标，修复每帧 `obj_id` 跳变导致的丢跟问题，实时输出 3D 位置、线速度向量与提前量预测点（`lead_s`）。**完全只读，绝不自动移动机械臂。**

## 操作步骤
1. 可选填入目标关键词（留空则追踪全部桌面物体），调整滤波参数 `alpha / beta / lead_s`；
2. 点击 **「启动追踪」**，右侧 **五联监控** 的 RGB 画面和 **3D 数字孪生**（勾选 `6D 追踪`）会实时画出速度箭头与预测落点；
3. 无需时点击 **「停止追踪」** 立即释放后台线程。

## v2.0 更新说明

升级 12-DoF `SE3ESKF` 与双后端（FoundationPose `:5055` 托管服务 + YOLOE/Open3D PCA-ICP 回退），`/stream/rgb` 与 `/stream/cam/{cam_id}` 渲染完整 6D HUD（2D 框、3D OBB、5.5 cm RGB XYZ 轴、品红前瞻箭头、Turbo 深度 PiP），支持拖动对准。
