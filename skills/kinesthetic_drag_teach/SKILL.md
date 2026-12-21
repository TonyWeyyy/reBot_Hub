---
name: kinesthetic_drag_teach
title: 交互式拖动示教录制
category: 拖动示教
description: 以锁死保位（HOLD_GRAVITY）安全待命，支持键盘 Space 开始/暂停拖动、G 切换夹爪开合（暂停时自动补录约 0.6s 夹爪动作段）、Enter 结束锁臂并命名保存至固定目录 teach_paths/，同时同步 Canonical 训练数据。
triggers: ["开始拖动示教", "拖动示教", "手拉示教", "教机械臂", "录制示教路径", "drag teach", "kinesthetic teach"]
risk_tier: L2_REAL_MOTION
---

# 交互式拖动示教录制 Skill

1. `teach.drag_session(action="open")`：在 `HOLD_GRAVITY` 安全保位待命状态开启示教会话，并挂载 Web 界面 + Linux `evdev` 双通道快捷键（300 ms 跨源防抖）；
2. 按 `Space` 在 `recording`（`FREE_TEACH` 零刚度拖动）与 `paused`（`HOLD_GRAVITY` 锁死保位）之间切换；
3. 按 `G` 切换夹爪开合；暂停状态下按 `G` 仅补录约 `0.6 s` 原地夹爪动作段，其余空闲等待时间自动跳过；
4. 按 `Enter` 结束示教、立即锁臂并停止 `evdev` 监听，输入路径名称后原子保存为 `${REBOT_ASSETS_ROOT}/teach_paths/<name>.json`。
