---
name: calibrate_and_autotune
title: 体检与 MIT kp/kd 自动调参
category: 标定运维
description: 先运行工作站中文体检清单 doctor，再在安全的 MuJoCo 闭环仿真中执行四阶段 MIT kp/kd 自动整定，输出 6 轴调参前后对比表，仅在人工确认后才应用与持久化。
triggers: ["自动调参", "调参", "整定", "体检", "MIT调参", "kp", "kd", "autotune", "doctor"]
risk_tier: L3_CONTACT_OR_CALIB
---

# 体检与 MIT kp/kd 自动调参

## 这是干嘛用的
帮你一键回答两个问题：
1. **工作站现在健康吗？**（CAN0、udev、环境隔离、传感器与标定新鲜度中文清单）；
2. **MIT 电机增益 `kp / kd_near / kd_far` 要怎么调更稳？** 在 **MuJoCo 闭环仿真** 中模拟阶跃响应，评估超调量、阻尼比 `ζ`、稳态误差与拟合优度 `R²`，给出 6 轴调参前后对比表。

## 操作步骤
1. 点击 **「运行体检与仿真调参」**（默认 `backend: mujoco`、`apply_immediately: false`，**绝不自动改实机**）；
2. 检查中文体检清单中的异常项（红/黄提示）与 6 轴前后对比表；
3. 确认指标改善后，再显式点击 **「确认应用至配置/实机」**；如手感不佳可随时点击 **「一键回滚」** 恢复旧增益。

## v2.0 更新说明

`set_mit_gains(..., update_nominal=True)` 同步 `_nominal_*` 防 Safe Home 覆盖；双向近远双构型验证；原子更新与完整回滚；支持单轴微调 `/tweak` 与 `±2°` 复核；Agent 输出 6 轴 Before→After→Δ% 报告；修复 Doctor `OK` 大小写。
