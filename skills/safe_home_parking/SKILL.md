---
name: safe_home_parking
title: 防坠臂安全回零停泊
category: 安全动作
description: 作业结束后先安全松开夹爪，再通过 L0 限速防坠臂轨迹平滑回到机械零位停泊，防止无抱闸电机突然掉电砸桌。
triggers: ["安全停泊", "下电停泊", "收臂停泊", "park arm", "safe park"]
risk_tier: L2_REAL_MOTION
---

# 防坠臂安全回零停泊

1. 调用 `teleop.gripper_set` 张开夹爪；
2. 调用 `teleop.safe_home` 执行 L0 限速防坠臂回零轨迹并保持重力保位待机。
