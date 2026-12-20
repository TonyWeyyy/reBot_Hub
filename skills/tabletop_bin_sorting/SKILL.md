---
name: tabletop_bin_sorting
title: 桌面多物分类收纳（分拣入盘）
category: 抓取搬运
description: 连续扫描桌面多物体，自动将红色方块归位至绿色托盘，将蓝色杯子整理至左侧安全区并回准备位。
triggers: ["整理桌面", "分类收纳", "分拣", "收拾桌面", "sorting", "tidy up", "clean table"]
risk_tier: L2_REAL_MOTION
---

# 桌面多物分类收纳（分拣入盘）

0. 先张爪并调用 `teleop.move_ready(settle_s=0.4)` 回到桌面观察 HOME 位；
1. 先识别全部桌面物体并构建避障场；
2. 抓取 `red_block` 并放入 `green_tray`；
3. 重新观测桌面并抓取 `blue_cup` 放置至左侧收纳区 `[0.25, 0.16, 0.055]`；
4. 完成后回到观测准备位。
