---
name: teach_path_replay
title: 已命名示教路径回放
category: 拖动示教
description: 从固定目录 teach_paths/ 按名称加载示教路径，执行起点关节偏差、装配哈希、关节限位和自碰撞预检后，以事件保留重采样和平滑余弦引线回放轨迹（支持 0.5x–1.2x 倍速、影子预演、Space 暂停/继续与 Esc 中止）。
triggers: ["回放示教路径", "运行示教路径", "重跑示教路径", "执行示教路径", "replay teach path", "run taught path"]
risk_tier: L2_REAL_MOTION
---

# 已命名示教路径回放 Skill

1. `teach.replay_path`：根据参数 `path_name` 加载 `${REBOT_ASSETS_ROOT}/teach_paths/<name>.json`，并核验机器人配置、装配哈希、关节限位和自碰撞。普通回放须人工确认右侧墙面净空；
2. 采用事件保留重采样，完整保留夹爪开合与分段边界，起始段自动执行平滑余弦引线过渡（默认 `<= 0.50 rad/s`）；
3. 支持在技能库「已录制路径」专区直接选择路径、倍速、影子预演，或将该节点串联进多步任务图。
