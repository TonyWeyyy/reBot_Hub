---
name: pick_and_place_tactile
title: 视触觉闭环抓放（含障碍物避让）
category: 抓取搬运
description: 使用 Gemini 305/2 RGB-D 检测桌面物体、更新 CBF 障碍场、规划三层容错抓姿（SideCup/OBB）、执行 AUTO 或 L1–L6 触觉抓取与 2 cm 试抬并柔顺放到目标容器或位置。
triggers: ["抓取", "抓起", "拿起", "拿取", "放到", "放入", "放置", "抓放", "pick", "grasp", "place"]
risk_tier: L2_REAL_MOTION
---

# 视触觉闭环抓放 Skill

0. **先张爪回 HOME**：先调用 `teleop.gripper_set(open)` 与 `teleop.move_ready(settle_s=0.4)` 移至桌面观察 HOME 位并等待稳定；
1. 再调用 `perception.detect_scene` 识别桌面全部物体并写入 `BeliefStore`；
2. 调用 `perception.update_obstacles` 将非目标物体发布到 L0 100 Hz CBF-QP；
3. 调用 `grasp.plan_candidates` 优先为直立空心杯规划斜侧抱抓（SideCup），否则 OBB 几何规划并校验链式 IK；
4. 调用 `grasp.execute_pick` 执行 AUTO 或 L1–L6 触觉抓取与 2 cm 微试抬；
5. 调用 `grasp.execute_place` 执行容器杯口避让放置与垂直退回。

## v2.0 更新说明

修正 V13.1 SEN0705 指尖中心常量（`+11.56 mm`）与指尖感知桌面间隙；彻底禁止自动填写或持久化 `selected_target`；新增可折叠参数微调抽屉、Agent `update_visual_grasp_params` / `open_gripper` 工具与多处打开夹爪按钮。

## AUTO 抓取确认

选择 AUTO 后先检查双指核验和空载归零。接触后观察探测刚度、屈曲提示和实时限值。仅当实时控制器报告本次抓取已稳定持物，才进入 2 cm 试抬。若试抬后不稳定，停止搬运，先承托物体再处理。称重无效时按未知重量处理。
