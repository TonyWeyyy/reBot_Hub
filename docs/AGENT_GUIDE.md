# ReBot Agent 使用与开发指南

> 适用范围：ReBot Hub **v2.0** 硬件装配升级与智能 Agent 重构阶段（默认本地模型：`qwen3:14b`）。

> **v2.0 新增 Agent 交互能力**：
> - 新增工具：`update_visual_grasp_params`（对话调整工作空间半径、抓/放 XYZ 补偿、下探偏置、桌面间隙、力度档位与 CBF 开关）、`open_gripper`（一键打开夹爪）。
> - 新增向导卡片：`TcpPivotWizardCard`（TCP 拖动引导→锁定锚点→原地环绕）、`GripperCheckCard`（夹爪行程/力矩/SEN0705 自检）、`TactileCalibCard`（渐进式 6 步触觉标定向导，1–3 必做热重载、4–6 可跳过）、`ParameterTunerCard`。
> - 卡片 REST 响应统一支持 `agent_message` 回执自动写入对话流；`MIT 自动调参` 应用后自动输出 6 轴 Before→After→Δ% Markdown 表格；视觉抓取**绝不自动填写或持久化目标标签**。

ReBot Agent 是面向 B601-RS 工作站的统一工程智能体，支持**系统问答、只读诊断、机器人操作编排、授权联网研究、隔离代码开发**五类能力。默认全部走本地推理与离线知识检索，**云端推理、联网搜索和代码合入分别独立授权**。

## 1. 五类工作模式与权限边界

在聊天工具栏的「助手模式」下拉框可选择 **自动识别** 或手动切换以下模式：

| 模式 | 用途 | 暴露工具范围 | 默认权限 |
| --- | --- | --- | --- |
| `help`（系统助手） | 讲解界面功能、参数单位、操作步骤、源码实现核查 | 仅 `L0_READ_ONLY`（功能目录、知识检索、源码只读、硬件检查、页面导航） | 只读，零运动工具 |
| `diagnose`（只读诊断） | 结合装配、标定、安全锁存和 ERROR 日志排查故障 | `L0_READ_ONLY` + `diagnose_runtime_anomalies` + 状态/标定/日志检查 | 只读，零运动工具 |
| `operate`（机器人操作） | 编排技能、Hybrid 任务图、抓放与标定流程 | 现有控制与审批卡工具（含 Tier 0 `<20 ms` 急停直通） | 沿用运动审批 |
| `research`（技术研究） | 调研论文、开源项目与公开技术文档，输出比较与验证建议 | `L0_READ_ONLY` + 按次授权的 `search_public_web` / `fetch_public_doc` | 联网按次授权 |
| `develop`（隔离开发） | 阅读源码、编写功能/测试、Bubblewrap 沙箱校验并生成可审查 diff | 隔离快照 + `bwrap` 校验 + 审查报告 | 本机人工确认合入 |

> 安全红线：咨询类问题（如「帮我解释自动手眼标定」「不要执行，只讲解」）自动路由为只读 `help` 模式，**不会因为出现“标定/抓取”等关键词就触发任务**；`help`、`diagnose`、`research` 模式在后端硬性排除所有非 `L0_READ_ONLY` 工具。

## 2. 混合双轨 ReAct 架构与 8 组工具

- **快路径**：简单单步硬件事实（如「我现在用的是什么夹爪？」「硬爪支持触觉吗？」）及本地模型离线状态直接返回可核实结果，避免多余模型往返。
- **多步 ReAct 工具循环**：复杂问询、诊断与技术研究按计划执行多步工具调用（`help` 最多 4 步，`diagnose` / `research` 最多 6 步），实时推送 `plan` 与工具执行轨迹；工具失败时会附带换路提示，未查证的事实明确标注。

已注册的 8 组新工具：

1. **Hub 功能查询**：`query_hub_features` — 检索功能目录（含入口、步骤、单位、硬件要求、限制与源码路径）。
2. **项目知识检索**：`search_hub_knowledge`、`read_project_file` — 基于 SQLite FTS5 + 中文二元分词 + 符号加权 + 目录前缀过滤，并支持安全白名单只读源码（最多 120 行，严禁访问 `.env`、密钥、符号链接与仓库外路径）。
3. **硬件检查**：`inspect_hardware_workbench` — 读取当前生效装配、夹爪能力（`gripper_capabilities`）、自定义 CAD 附件、标定新鲜度、24 组合摘要与档案清单。
4. **运行诊断**：`diagnose_runtime_anomalies` — 关联汇总急停/过流锁存、装配哈希、过期标定项与近期 ERROR 日志。
5. **页面导航**：`navigate_hub_panel` — 返回可点击的页面跳转目标（纯 UI 导航）。
6. **技术研究**：`search_public_web`、`fetch_public_doc` — 仅在本次请求勾选「允许联网搜索公开资料」并通过本机授权后才会注入工具列表。
7. **开发工作区**：`inspect_dev_jobs`、`start_isolated_dev_job`（启动仅限 `develop` 模式）。
8. **代码审查**：`inspect_dev_job_review` — 只读返回差异摘要、风险路径、依赖变化与测试报告（合入只能通过本机审查按钮完成）。

## 3. 多会话、分层记忆与知识库

- **本地知识库**：索引持久化于 `${REBOT_ASSETS_ROOT}/hub_agent/knowledge.sqlite`，覆盖 `README.md`、`docs/`、`apps/web/src/`、`apps/packages/`、`packages/`、`plugins/`、`skills/`、`tests/`、`scripts/` 与非敏感 `configs/`。
- **可选语义重排**：若环境变量 `REBOT_LOCAL_EMBEDDINGS` 指向本地句向量模型目录，会在纯离线前提下对词法候选做重排。
- **多会话与长期记忆**：
  - 「历史」面板支持按关键词检索所有会话、查看轮数、恢复对话或删除会话。
  - 「记忆」面板支持按 **偏好 / 硬件 / 项目 / 故障** 分类筛选、内联添加与删除；诊断回答底部提供可选的「保存到故障记忆」按钮（不会静默写入）。
  - **实时状态始终优先于历史记忆**。

## 4. 模型调度、联网授权与研究引擎

- **默认本地模型**：默认使用 `ollama`（如 `qwen3:14b`），`trust_env=False` 直连本机端口，**取消任何未经授权的自动云端降级**。
- **三项独立授权（仅对下一条请求生效）**：
  1. 允许联网搜索公开资料；
  2. 允许云端模型回答；
  3. 另行允许向云端共享历史、设备状态、源码、日志、测试结果与附件。
- **多引擎开箱可用**：
  - 支持直接粘贴公开 `https://` 链接；
  - 优先使用配置的 SearXNG（`REBOT_SEARCH_URL`）、`TAVILY_API_KEY` 或 `BRAVE_API_KEY`（可在「本次授权」面板保存本机 SearXNG 地址）；
  - 未配置时自动回退至免密钥的 **arXiv Atom API + GitHub Search API + DuckDuckGo**；
  - SSRF 防护拦截回环（`127.0.0.0/8`, `::1`）、私有局域网（`10/8`, `172.16/12`, `192.168/16`, `fc00::/7`）、链路本地（`169.254/16`）与 `.local` 等内网域名，并兼容本机 TUN Fake-IP（`198.18.0.0/15`）访问公网域名。

## 5. Codex 式隔离开发助手（DevJobs）

- **沙箱隔离**：使用 Bubblewrap (`bwrap`) 在独立临时快照中运行检查（`--unshare-all`、`--clearenv`、`--ro-bind`、`prlimit`），严禁访问 CAN、串口、摄像头、真实标定数据、宿主网络与用户密钥。
- **24 步多工具编码循环**：支持 `plan`、`list_files`、`search`、`read`、`edits`、`run_check`、`finish` 七类结构化动作，自动推断并执行 `python`、`skills`、`typecheck`、`mobile_typecheck`、`web`、`mujoco` 及对应 `tests/test_*.py`。
- **持久化与按文件冲突保护**：
  - 任务状态、计划、检查报告、差异与基准哈希持久化至 `${REBOT_ASSETS_ROOT}/hub_agent/dev_jobs.sqlite`；重启网关后原 `review` / `applied` 任务保留，`running` 任务标记为中断失败。
  - 合入前仅逐个比对**改动目标文件**的基准 SHA-256（新建文件检查宿主路径是否仍不存在），无关文件改动不会误拦合入；遇到冲突立即中止并完整保留补丁差异。
  - 合入接口（`POST /api/agent/jobs/{id}`）要求本机来源与 `X-ReBot-Review: <job_id>` 请求头，**禁止通过聊天、远程 MCP 或手机端合入**。涉及 `rt_daemon`、`gateway`、`sensor_daemon`、`rebot_contracts`、安全/驱动/标定等文件的修改会以红色「重点审查」标记，合入后**不自动重启或部署至实机**。

## 6. 评测与验证命令

```bash
# 100 题中文问答路由与零误触检查（离线）
.envs/hub/bin/python scripts/eval_hub_agent.py

# 使用本机 Ollama qwen3:14b 生成待人工评分结果
.envs/hub/bin/python scripts/eval_hub_agent.py --local --output /tmp/hub-qa.jsonl

# Agent 工具隔离、研究 SSRF、DevJobs 持久化与三类 bwrap 端到端测试
.envs/hub/bin/python -m pytest -v tests/test_hub_workspace.py tests/test_agent_e2e_dev_and_research.py
```
