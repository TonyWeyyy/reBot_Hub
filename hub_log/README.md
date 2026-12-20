# ReBot Hub Runtime Logs (`hub_log/`)

每次运行 ReBot Hub（`rebot desktop` / `rebot up` / `rebot rt start` / `rebot sensor start` / `rebot graph run` / `rebot mcp`）都会自动在此目录创建一个带时间戳的会话文件夹，并更新 `latest` 软链接指向最近一次运行。

## 目录结构

```text
hub_log/
├── latest -> <YYYYMMDD_HHMMSS>_<component>_<backend>/
└── <YYYYMMDD_HHMMSS>_<component>_<backend>/
    ├── session_meta.json   # 启动参数、Profile、后端、传感器模式、Python 环境、PID
    ├── hub.log             # 全栈按时间顺序的详细运行日志（L0 RT / L1 Sensor / L2 Graph / L3 Agent / Voice / Gateway）
    ├── errors.log          # 仅 WARNING / ERROR / CRITICAL 与完整 Python 异常栈（排查问题优先看这里）
    ├── events.jsonl        # 结构化 JSONL 事件流（Agent 对话、LLM 降级原因、任务图节点入参/失败原因、语音事件、急停/故障、慢/错 HTTP 接口）
    ├── desktop_qt.log      # Qt6 桌面端壳日志、Chromium JS 控制台告警/报错、渲染进程崩溃与退出清理耗时
    └── rt_daemon.log       # 独立 .envs/rt 实时安全核子进程日志（真机 / --split-processes 模式）
```

## 快速排查命令

```bash
# 查看最近一次运行的错误摘要
.envs/hub/bin/rebot logs errors

# 查看最近一次运行的完整日志末尾 120 行
.envs/hub/bin/rebot logs tail --lines 120

# 查看结构化事件流（Agent / 任务图 / 插件 / 硬件故障）
.envs/hub/bin/rebot logs tail --file events.jsonl --lines 60

# 列出历史日志会话
.envs/hub/bin/rebot logs list
```

- 默认自动保留最近 30 次会话（可通过环境变量 `REBOT_LOG_KEEP_SESSIONS` 调整），单个日志文件上限 20 MB × 3 轮转。
- 如需开启更细的 `DEBUG` 级别日志，可在启动前设置 `REBOT_LOG_LEVEL=DEBUG`。
