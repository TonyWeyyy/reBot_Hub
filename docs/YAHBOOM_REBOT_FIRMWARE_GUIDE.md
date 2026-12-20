# Yahboom YB-MAE01 (CI1302) 刷入 ReBot Hub 专属原生语音词条指南

> **为什么需要一次性烧录固件？**
> Yahboom 语音模块（`YB-MAE01-V1.0`）内部是 **启英泰伦 CI1302 离线芯片**。出厂固件只烧录了小车词条（如「小车停止」「小车前进」「打开蓝灯」）；芯片本身对未烧录进 Flash 的句子不会输出任何串口帧。
>
> **ReBot Hub 已原生内置全套 `0x30..0x46` ReBot 专属命令词映射**（[`configs/voice_yahboom.yaml`](../configs/voice_yahboom.yaml)），且与出厂词条 `0x01..0x2C` 零冲突。只需按下面 4 步一次性刷入模块 Flash，之后在 ReBot Hub 里就可以直接说 **「你好小博 → 立刻急停 / 安全归位 / 观察桌面 / 抓蓝色杯子 / 闭合夹爪 / 恒力擦拭 / 自动调参…」**，无需再背任何「小车」对照表！

---

## 5 分钟一次性定制烧录步骤（模块自带 Type-C，无需额外烧录器）

1. **导入 ReBot 词条表生成固件（`.bin`）**
   - 打开亚博官方语音模块定制教程页：`https://www.yahboom.com/study/Voice-ASR-TTS`（“自定义词条与固件生成”章节）及启英泰伦 AI 平台 `https://aiplatform.chipintelli.com`。
   - 选择芯片 **CI1302**、串口波特率 **115200**、协议格式 **`AA 55 00 <ID> FB`**（5 字节无校验，唤醒帧 `AA 55 03 00 FB`）。
   - 直接对照 [`configs/yahboom_rebot_words_ci1302.csv`](../configs/yahboom_rebot_words_ci1302.csv) 填入 23 条 ReBot 原生语音词与对应的 16 进制串口发送码，点击生成固件 `.bin`。

2. **拨动开关进入烧录模式**
   - 拔下模块 Type-C 线，把模块侧面滑动拨码开关拨到 **左侧 `1` 档（CI1302 刷机模式）**，再插回电脑 Type-C 口。

3. **使用官方烧录工具刷入 `.bin`**
   - 用启英泰伦 / 亚博官方 `PACK_UPDATE_TOOL` 选中串口（`/dev/myspeech` 或 Windows COM 口）和刚才生成的 `.bin`，点击开始升级，约 30 秒完成。

4. **拨回正常通信档 & 立即验证**
   - 拔下 Type-C，将侧面开关拨回 **右侧（STC8 正常通信档）** 再插回电脑。
   - 运行一条命令实测你刚刷入的 ReBot 原生词：
     ```bash
     cd /home/tony/wey/rebot_developer/rebot_hub
     .envs/hub/bin/rebot voice yahboom-probe --listen 15
     ```
   - 说出 **「你好小博 → 观察桌面 / 立刻急停 / 抓蓝色杯子」**，终端会直接打印 `FRAME AA 55 00 3B FB -> label=观察桌面` 等，打开 ReBot Hub 即可直接纯原生 ReBot 话术控制！
