import React from "react";
import {
  BookOpen,
  Box,
  Cpu,
  Hand,
  MessageSquare,
  OctagonAlert,
  Play,
  ShieldCheck,
  Sparkles,
  X,
  Zap,
} from "lucide-react";

interface QuickStartModalProps {
  open: boolean;
  configuredProviders: string[];
  onClose: () => void;
  onNavigate: (tab: "monitor" | "twin" | "skills" | "graph" | "urdf" | "calib" | "mlrl" | "mcap") => void;
  onTryPrompt: (prompt: string) => void;
}

export const QuickStartModal: React.FC<QuickStartModalProps> = React.memo(
  ({ open, configuredProviders, onClose, onNavigate, onTryPrompt }) => {
    if (!open) return null;
    const hasCloud = configuredProviders.length > 0;

    return (
      <div className="rb-modal-backdrop" onClick={onClose}>
        <div className="rb-modal-card" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="ReBot Hub 新手上路指南">
          <div className="rb-modal-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="rb-brand-mark">
                <BookOpen size={13} strokeWidth={2.2} />
              </span>
              <div>
                <h3 style={{ margin: 0, fontSize: 15, fontWeight: 650 }}>ReBot Hub 新手 3 分钟上手指南</h3>
                <div className="rb-muted" style={{ fontSize: 11.5 }}>
                  面向 Seeed Studio reBot Arm B601-RS · 零风险仿真起手 → 影子预演 → 实机闭环
                </div>
              </div>
            </div>
            <button type="button" className="rb-icon-btn" onClick={onClose} aria-label="关闭引导">
              <X size={16} />
            </button>
          </div>

          <div className="rb-guide-steps">
            <div className="rb-guide-step">
              <div className="rb-guide-num rb-mono">01</div>
              <div className="rb-guide-body">
                <h4>先看顶部模式栏：永远从 Sim / Dry-Run 开始</h4>
                <p>
                  顶部左侧 4 档模式由安全到实机递进：<strong>Sim</strong>（MuJoCo 仿真，零风险练手）→{" "}
                  <strong>Dry-Run</strong>（只在 3D 数字孪生里显示蓝晶影子轨迹，不动真机）→ <strong>Step</strong>（每步审批）→{" "}
                  <strong>Auto</strong>（真机自动闭环）。
                </p>
              </div>
            </div>

            <div className="rb-guide-step">
              <div className="rb-guide-num rb-mono">02</div>
              <div className="rb-guide-body">
                <h4>模型怎么选？哪些免费 / 哪些付费？</h4>
                <p>
                  {hasCloud ? (
                    <>
                      当前已检测到可用来源：<strong className="rb-text-ok">{configuredProviders.join(" / ")}</strong>（右下角模型菜单亮绿点即可直接选）。
                    </>
                  ) : (
                    <>当前默认使用内置 <strong>Offline Deterministic（离线零费用）</strong>，所有 15 套技能、急停与常用抓放指令无需 API Key 即可运行。</>
                  )}
                  <br />• <strong>免费 / 免费额度</strong>：Offline Deterministic（免网免密）、本地 Ollama/vLLM（4090 D 零费用）、Google Gemini 4 / 智谱 / 通义千问 / 豆包（注册含免费额度）。
                  <br />• <strong>按量付费</strong>：DeepSeek（几元即可用很久）、Kimi K3.1 Pro、OpenAI、Claude（可在「黑盒与设置 → 模型库」填 Key 并一键测速）。
                </p>
              </div>
            </div>

            <div className="rb-guide-step">
              <div className="rb-guide-num rb-mono">03</div>
              <div className="rb-guide-body">
                <h4>三种最常用的操控方式</h4>
                <p>
                  • <MessageSquare size={11} style={{ verticalAlign: "-1px" }} /> <strong>右侧 Agent 对话 / 语音</strong>：直接说「抓取蓝色杯子放到托盘，轻一点」「整理桌面」「把杯子递给我」。
                  <br />• <Zap size={11} style={{ verticalAlign: "-1px" }} /> <strong>左侧「技能库」卡片画廊</strong>：15 套现成技能，按分类浏览、一键预演或进入「混合任务图」调参。
                  <br />• <Hand size={11} style={{ verticalAlign: "-1px" }} /> <strong>「ML & RL 工坊」拖拽示教</strong>：开启 `FREE_TEACH` 零刚度模式，手拉机械臂录下动作并 1:1 复现。
                </p>
              </div>
            </div>

            <div className="rb-guide-step danger">
              <div className="rb-guide-num rb-mono">04</div>
              <div className="rb-guide-body">
                <h4>
                  <OctagonAlert size={13} style={{ verticalAlign: "-2px", marginRight: 4 }} />
                  B601-RS 无抱闸真机安全铁律
                </h4>
                <p>
                  真机 48V 上电时，机械臂没有机械抱闸：<strong>严禁直接拔电源或强行断电</strong>！遇到任何异常请立刻按左侧栏底部红色{" "}
                  <strong>E-STOP</strong>（或键盘 <code>Pause</code> / <code>F12</code>），系统会进入高阻尼重力保位绝不坠臂；收工务必先点{" "}
                  <strong>「归位」</strong> 停稳后再点「失能」。
                </p>
              </div>
            </div>
          </div>

          <div className="rb-modal-foot">
            <span className="rb-muted" style={{ fontSize: 11.5 }}>
              <ShieldCheck size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />
              随时点击顶部「指南」可再次打开本页
            </span>
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className="rb-btn"
                onClick={() => {
                  onClose();
                  onNavigate("skills");
                }}
              >
                <Zap size={12} />
                浏览 15 套技能库
              </button>
              <button
                type="button"
                className="rb-btn"
                onClick={() => {
                  onClose();
                  onNavigate("twin");
                }}
              >
                <Box size={12} />
                查看 3D CAD 孪生
              </button>
              <button
                type="button"
                className="rb-btn"
                onClick={() => {
                  onClose();
                  onNavigate("mcap");
                }}
              >
                <Cpu size={12} />
                配置模型与 Key
              </button>
              <button
                type="button"
                className="rb-btn rb-btn-primary"
                onClick={() => {
                  onClose();
                  onTryPrompt("抓取蓝色杯子放到托盘，用轻一点的力度");
                }}
              >
                <Play size={12} />
                立刻试玩一次抓杯
              </button>
            </div>
          </div>
        </div>
      </div>
    );
  }
);
