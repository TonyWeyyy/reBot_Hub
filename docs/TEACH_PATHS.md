# 拖动示教与路径回放

## 录制

1. 在对话框输入「开始拖动示教」。等待卡片显示待命。真机电机未使能时会拒绝开启示教。
2. 按 Space 开始录制，再按 Space 请求保位。确认已暂停后，再调整站姿或操作夹爪。若提示无法确认保位，请检查实时控制状态。
3. 按 G 切换夹爪。待命阶段的操作用于准备。暂停期间只补录夹爪动作时段，默认 0.6 秒，记录实际反馈。其余暂停时间不会写进轨迹。使用 v13 触觉夹爪的真机保留闭环抓取限制，直接闭合可能被拒绝。
4. 按 Enter 结束。输入名称或说「命名为 倒水」。重名时可改名或明确确认覆盖。命名草稿保存在内存中，关闭网关前请保存。
5. 输入「查看示教路径」核对结果。默认目录为 `${REBOT_ASSETS_ROOT}/teach_paths/`，可在 `configs/hub.yaml` 的 `teach` 段调整。删除命名路径会保留已经同步的 Canonical 训练数据。

全局监听启用时，即使窗口失焦，Linux 键盘仍会触发示教操作。请在进入命名阶段后再用键盘输入文字。需要只使用界面热键时，可设置 `teach.enable_evdev: false`。F12 和 Pause 急停由实时层单独处理。

## 回放

输入「运行示教路径 倒水」。先核对名称、执行模式、起点偏差和关节及自碰撞预检结果，再选择影子预演或批准运行。预演不下发运动指令。真机实际回放要求处于 REAL_STEP 或 REAL_AUTO 模式，并核对全臂实体净空。切换模式、修改路径、重新示教或急停后请重新申请回放。

回放时按 Space 暂停或继续，按 Esc 中止。若未确认回放停止，请检查实时状态。系统会根据关节速度和夹爪速度限制延长动作时间，实际时长可能超过录制时长。普通回放没有固定右墙保护，盲区需要人工核对。

## 网关接入

- 通过 `GET /api/teach/paths/{name}/preview` 获取精确路径名及 `revision`。直接调用 `POST /api/teach/paths/replay` 执行真机回放时，提交同一名称、版本和明确的执行模式。
- 通过 `PATCH /api/teach/paths/{name}`（参数 `new_name`、`overwrite`、`description`）重命名已保存路径，并可通过 `DELETE /api/teach/paths/{name}` 删除（保留 Canonical 训练数据）。
- 技能库已内置 `kinesthetic_drag_teach`（调用 `teach.drag_session` 插件）与 `teach_path_replay`（调用 `teach.replay_path` 插件），并在「具身技能库 → 拖动示教」提供内嵌示教控制台与「已录制示教路径」卡片（支持倍速、预演、回放、编辑任务图、重命名与删除）。
- 对话卡片通过 `card_id` 关联一次性审批。取消时使用 `POST /api/teach/approvals/{card_id}/cancel`。仅执行影子预演会保留审批。
- 监控 `free_teach.state`、`input_error`、`guard_reason` 和 `replay_error`。后台启动成功只表示已接受请求。保存结果中的 `canonical_warning` 表示命名文件已写入，但训练数据同步失败。
