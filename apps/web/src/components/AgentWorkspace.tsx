import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { AgentExtras, AgentJob, AgentOptions, ReBotClient } from "@rebot/protocol-sdk";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import highlight from "rehype-highlight";
import "highlight.js/styles/github-dark.css";
import { HubActionDialog, type HubActionDialogState } from "./HubActionDialog";

export function agentId() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
}

export interface QuickPromptItem {
  label: string;
  desc: string;
  prompt: string;
  group: "核心任务" | "标定与诊断";
}

export const DEFAULT_QUICK_PROMPTS: QuickPromptItem[] = [
  { group: "核心任务", label: "视觉抓取", desc: "打开观测位姿与抓放控制台", prompt: "我想做视觉抓取" },
  { group: "核心任务", label: "手掌追踪", desc: "启动 palm_follow_v14 独立窗口", prompt: "我想做机械臂追踪手掌" },
  { group: "核心任务", label: "数字孪生", desc: "3D 拖拽虚拟臂并双向同步", prompt: "我想做数字孪生控制机械臂" },
  { group: "核心任务", label: "观察场景", desc: "识别桌面当前物体", prompt: "识别桌面有什么物体" },
  { group: "核心任务", label: "安全归位", desc: "低速平滑回到安全零位", prompt: "安全归位" },
  { group: "标定与诊断", label: "设置夹爪", desc: "标定开合角度并保存行程", prompt: "我要设置夹爪开合" },
  { group: "标定与诊断", label: "设置 HOME", desc: "拖动示教并保存新 HOME", prompt: "我要设置home位置" },
  { group: "标定与诊断", label: "手眼标定", desc: "三阶段向导 + ArUco 实时画面", prompt: "我要做摄像头手眼标定" },
  { group: "标定与诊断", label: "重力补偿诊断", desc: "查看参数与辨识健康度", prompt: "检查重力补偿和系统参数状态" },
  { group: "标定与诊断", label: "重力补偿测试", desc: "手动拖拽验证悬停不下坠", prompt: "我想开启重力补偿手动拖拽测试，看看移动不同位置是否稳定不下坠" },
];

type Session = Awaited<ReturnType<ReBotClient["agentWorkspace"]>>;
type Props = {
  client: ReBotClient;
  busy: boolean;
  tab: string;
  setTab: (t: string) => void;
  config: AgentOptions;
  setConfig: (v: AgentOptions) => void;
  restore: (s: Session["history"]) => void;
  go: (page: string, key: string) => void;
  onQuickPrompt?: (prompt: string) => void;
  onMeta?: (meta: { pendingReviewCount: number; filesCount?: number }) => void;
};

const JOB_STATE_LABEL: Record<string, string> = {
  running: "进行中",
  review: "待审查",
  failed: "检查失败",
  applied: "已合入",
  cancelled: "已取消",
};

export function AssistantText({ text }: { text: string }) {
  return (
    <div className="rb-assistant-text hub-markdown">
      <Markdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[highlight]}
        components={{
          img: ({ alt }) => <span>{alt}</span>,
          a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}

function ColoredDiff({ diff }: { diff: string }) {
  return (
    <pre className="hub-diff">
      {diff.split("\n").map((line, idx) => {
        const cls = line.startsWith("+++") || line.startsWith("---")
          ? "hub-diff-file"
          : line.startsWith("@@")
          ? "hub-diff-hunk"
          : line.startsWith("+")
          ? "hub-diff-add"
          : line.startsWith("-")
          ? "hub-diff-del"
          : "";
        return <div key={idx} className={cls}>{line || " "}</div>;
      })}
    </pre>
  );
}

function DevJobCard({
  client,
  job,
  onChange,
  onError,
}: {
  client: ReBotClient;
  job: AgentJob;
  onChange: (next: AgentJob) => void;
  onError: (msg: string) => void;
}) {
  const [dialog, setDialog] = useState<HubActionDialogState | null>(null);

  function ask(action: "apply" | "cancel") {
    setDialog({
      mode: "confirm",
      tone: action === "apply" ? "warning" : "danger",
      title: action === "apply" ? "确认合入本机项目" : "取消 / 拒绝合入",
      description: action === "apply"
        ? "将已审查的代码差异写入本机正式仓库。不会自动重启服务或部署到真机，目标文件如被修改将自动阻止合入。"
        : "终止该隔离开发任务并放弃合入当前修改？",
      confirmLabel: action === "apply" ? "确认合入" : "确认取消",
      onCancel: () => setDialog(null),
      onConfirm: () => {
        setDialog(null);
        void client.agentJob(job.id, action, job.revision)
          .then(onChange)
          .catch(e => onError(String(e)));
      },
    });
  }

  return (
    <div className="rb-card" style={{ gap: 6 }}>
      <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
        <strong>隔离开发 · {JOB_STATE_LABEL[job.state] ?? job.state}</strong>
        <span className="rb-mono rb-muted" style={{ fontSize: 11 }}>{job.id.slice(0, 10)}</span>
      </div>
      {job.goal && <div className="rb-muted" style={{ fontSize: 12 }}>{job.goal}</div>}
      {!!job.plan?.length && (
        <div className="rb-muted" style={{ fontSize: 11.5 }}>计划：{job.plan.join(" → ")}</div>
      )}
      {job.summary && <div style={{ fontSize: 12 }}>总结：{job.summary}</div>}
      <details open={job.state === "running"}>
        <summary>进度（{job.events.length}）</summary>
        {job.events.map((e, i) => <div key={i} style={{ fontSize: 11.5 }}>{e}</div>)}
      </details>
      {job.checks.map(c => (
        <details key={c.check}>
          <summary>{c.ok ? "通过" : "未通过"} · {c.check}</summary>
          <pre>{c.output}</pre>
        </details>
      ))}
      {[...job.risk, ...(job.dependencies || [])].map(k => (
        <div key={k} className="rb-text-danger" style={{ fontSize: 12 }}>重点审查 · {k}</div>
      ))}
      {job.diff && (
        <details open={job.state === "review"}>
          <summary>查看代码差异</summary>
          <ColoredDiff diff={job.diff} />
        </details>
      )}
      <div className="rb-row" style={{ gap: 8, flexWrap: "wrap" }}>
        {job.state === "review" && (
          <button type="button" className="rb-btn rb-btn-primary" onClick={() => ask("apply")}>
            确认合入本机项目
          </button>
        )}
        {["running", "review"].includes(job.state) && (
          <button type="button" className="rb-btn" onClick={() => ask("cancel")}>
            取消 / 拒绝合入
          </button>
        )}
      </div>
      <HubActionDialog dialog={dialog} />
    </div>
  );
}

const WORKSPACE_TABS = ["历史", "记忆", "功能目录", "开发任务", "本次授权"] as const;

export function AgentWorkspace({
  client,
  busy,
  tab,
  setTab,
  config,
  setConfig,
  restore,
  go,
  onQuickPrompt,
  onMeta,
}: Props) {
  const [data, setData] = useState<Session>();
  const [jobs, setJobs] = useState<AgentJob[]>([]);
  const [guides, setGuides] = useState<Awaited<ReturnType<ReBotClient["agentGuides"]>>>([]);
  const [query, setQuery] = useState("");
  const [error, setError] = useState("");
  const [infoMsg, setInfoMsg] = useState("");
  const [category, setCategory] = useState("偏好");
  const [noteFilter, setNoteFilter] = useState("全部");
  const [noteDraft, setNoteDraft] = useState("");
  const [searchUrl, setSearchUrl] = useState("");
  const [researchInfo, setResearchInfo] = useState<{ has_tavily_key: boolean; has_brave_key: boolean; fallback_engines: string[] }>();
  const [dialog, setDialog] = useState<HubActionDialogState | null>(null);

  const refresh = () => client.agentWorkspace(query).then(setData).catch(e => setError(String(e)));
  const refreshJobs = () => client.agentJobs().then(r => setJobs(r.jobs)).catch(e => setError(String(e)));

  useEffect(() => { if (!busy) void refresh(); }, [query, busy, tab]);
  useEffect(() => { client.agentGuides().then(setGuides).catch(e => setError(String(e))); }, [client]);
  useEffect(() => {
    if (tab === "开发任务") void refreshJobs();
    if (tab === "本次授权") {
      client.agentResearchConfig().then(r => {
        setSearchUrl(r.search_url);
        setResearchInfo({ has_tavily_key: r.has_tavily_key, has_brave_key: r.has_brave_key, fallback_engines: r.fallback_engines });
      }).catch(() => { /* remote callers stay read-only */ });
    }
  }, [tab, client]);

  const pendingReviewCount = jobs.filter(j => j.state === "review").length;
  useEffect(() => {
    onMeta?.({ pendingReviewCount, filesCount: data?.files });
  }, [pendingReviewCount, data?.files, onMeta]);

  async function open(id = "") {
    const history = id ? (await client.agentWorkspace("", id)).history : [];
    restore(history);
    setConfig({ ...config, session_id: id || agentId(), image: "", attachment: "", web: false, cloud: false, share: false });
    setTab("");
  }

  const visibleNotes = (data?.notes ?? []).filter(n => noteFilter === "全部" || n.category === noteFilter);
  const isWorkspaceTab = (WORKSPACE_TABS as readonly string[]).includes(tab);

  if (!tab && !error && !infoMsg) {
    return null;
  }

  return (
    <div style={{ position: "relative" }}>
      {error && (
        <button type="button" className="rb-mini-btn rb-text-danger" style={{ marginBottom: 4 }} onClick={() => setError("")}>
          {error} ×
        </button>
      )}
      {infoMsg && (
        <button type="button" className="rb-mini-btn rb-text-ok" style={{ marginBottom: 4 }} onClick={() => setInfoMsg("")}>
          {infoMsg} ×
        </button>
      )}

      {tab === "快捷指令" && (
        <div className="rb-composer-popover" role="dialog" aria-label="快捷指令">
          <div className="rb-row" style={{ justifyContent: "space-between", alignItems: "center" }}>
            <strong style={{ fontSize: 12.5 }}>快捷任务</strong>
            <button type="button" className="rb-composer-icon-btn" onClick={() => setTab("")} aria-label="关闭">
              <X size={13} />
            </button>
          </div>
          <div className="rb-quick-grid">
            {(["核心任务", "标定与诊断"] as const).map(group => (
              <div key={group} style={{ display: "contents" }}>
                <div className="rb-quick-group-title">{group}</div>
                {DEFAULT_QUICK_PROMPTS.filter(q => q.group === group).map(item => (
                  <button
                    key={item.label}
                    type="button"
                    className="rb-quick-item"
                    onClick={() => {
                      setTab("");
                      onQuickPrompt?.(item.prompt);
                    }}
                  >
                    <strong>{item.label}</strong>
                    <span>{item.desc}</span>
                  </button>
                ))}
              </div>
            ))}
          </div>
        </div>
      )}

      {isWorkspaceTab && (
        <div className="rb-composer-popover" role="dialog" aria-label="Agent 工作台">
          <div className="rb-row" style={{ gap: 8, alignItems: "center" }}>
            <div className="rb-ws-tabs" role="tablist">
              {WORKSPACE_TABS.map(t => (
                <button
                  type="button"
                  role="tab"
                  aria-selected={t === tab}
                  key={t}
                  className={`rb-ws-tab ${t === tab ? "active" : ""}`}
                  onClick={() => setTab(t)}
                >
                  {t}{t === "开发任务" && pendingReviewCount > 0 ? ` (${pendingReviewCount})` : ""}
                </button>
              ))}
            </div>
            <button type="button" className="rb-composer-icon-btn" onClick={() => setTab("")} aria-label="关闭">
              <X size={13} />
            </button>
          </div>

          {tab === "历史" && (
            <>
              <input
                className="rb-input"
                placeholder="搜索历史问题和回答"
                value={query}
                onChange={e => setQuery(e.target.value)}
              />
              {data?.sessions.length ? data.sessions.map(s => (
                <div className="rb-row" key={s.id} style={{ justifyContent: "space-between", gap: 6 }}>
                  <button type="button" disabled={busy} className="rb-mini-btn" style={{ flex: 1, textAlign: "left" }} onClick={() => open(s.id)}>
                    {s.title}{typeof s.count === "number" ? ` · ${s.count}轮` : ""}
                  </button>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    disabled={busy}
                    onClick={() => setDialog({
                      mode: "confirm",
                      tone: "danger",
                      title: "删除本地会话记录",
                      description: `确认删除会话「${s.title}」？`,
                      confirmLabel: "删除",
                      onCancel: () => setDialog(null),
                      onConfirm: () => {
                        setDialog(null);
                        void client.removeHistory("sessions", s.id).then(async () => {
                          if (s.id === config.session_id) await open();
                          void refresh();
                        }).catch(err => setError(String(err)));
                      },
                    })}
                  >
                    删除
                  </button>
                </div>
              )) : <div className="rb-muted" style={{ fontSize: 12 }}>暂无匹配会话</div>}
            </>
          )}

          {tab === "记忆" && (
            <div className="rb-stack" style={{ gap: 8 }}>
              <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
                {["全部", "偏好", "硬件", "项目", "故障"].map(c => (
                  <button
                    type="button"
                    key={c}
                    className={"rb-mini-btn " + (noteFilter === c ? "rb-btn-primary" : "")}
                    onClick={() => setNoteFilter(c)}
                  >
                    {c}
                  </button>
                ))}
              </div>
              <div className="rb-row" style={{ gap: 6 }}>
                <select className="rb-select" style={{ width: 84 }} value={category} onChange={e => setCategory(e.target.value)}>
                  {["偏好", "硬件", "项目", "故障"].map(c => <option key={c}>{c}</option>)}
                </select>
                <input
                  className="rb-input"
                  style={{ flex: 1 }}
                  placeholder="记录已确认的经验（当前实时状态优先于记忆）"
                  value={noteDraft}
                  onChange={e => setNoteDraft(e.target.value)}
                />
                <button
                  type="button"
                  className="rb-mini-btn"
                  disabled={!noteDraft.trim()}
                  onClick={() => {
                    void client.saveNote(category, noteDraft.trim()).then(() => {
                      setNoteDraft("");
                      void refresh();
                    }).catch(err => setError(String(err)));
                  }}
                >
                  保存
                </button>
              </div>
              {visibleNotes.length ? visibleNotes.map(n => (
                <div className="rb-row" key={n.id} style={{ justifyContent: "space-between", gap: 6 }}>
                  <span style={{ fontSize: 12 }}><b>{n.category}</b> · {n.body}</span>
                  <button
                    type="button"
                    className="rb-mini-btn"
                    onClick={() => {
                      void client.removeHistory("notes", n.id).then(() => refresh()).catch(err => setError(String(err)));
                    }}
                  >
                    删除
                  </button>
                </div>
              )) : <div className="rb-muted" style={{ fontSize: 12 }}>暂无记忆条目</div>}
            </div>
          )}

          {tab === "功能目录" && guides.map(g => (
            <details key={g.key}>
              <summary>{g.title}</summary>
              <div style={{ fontSize: 12, lineHeight: 1.65, padding: "4px 0" }}>
                <div>{g.content}</div>
                {g.units && g.units !== "—" && <div className="rb-muted">单位：{g.units}</div>}
                {g.requirements && g.requirements !== "—" && <div className="rb-muted">要求：{g.requirements}</div>}
                {g.limits && g.limits !== "—" && <div className="rb-muted">限制：{g.limits}</div>}
              </div>
              <button type="button" className="rb-mini-btn" onClick={() => { go(g.panel, g.key); setTab(""); }}>
                打开页面 ↗
              </button>
            </details>
          ))}

          {tab === "开发任务" && (
            <div className="rb-stack" style={{ gap: 8 }}>
              <div className="rb-row" style={{ justifyContent: "space-between" }}>
                <span className="rb-muted" style={{ fontSize: 11.5 }}>任务已持久化至本地 SQLite，重启后仍可审查待合入差异。</span>
                <button type="button" className="rb-mini-btn" onClick={() => void refreshJobs()}>刷新</button>
              </div>
              {jobs.length ? jobs.map(j => (
                <DevJobCard
                  key={j.id}
                  client={client}
                  job={j}
                  onChange={next => setJobs(prev => prev.map(x => x.id === next.id ? next : x))}
                  onError={setError}
                />
              )) : <div className="rb-muted" style={{ fontSize: 12 }}>暂无隔离开发任务</div>}
            </div>
          )}

          {tab === "本次授权" && (
            <div className="rb-stack" style={{ gap: 8, fontSize: 12 }}>
              <p style={{ margin: 0, color: "var(--text-2)" }}>
                仅对下一条请求有效。机械臂运动审批、联网授权和代码合入审批彼此独立。
              </p>
              {(["web", "cloud", "share"] as const).map((key, i) => (
                <label key={key} className="rb-row" style={{ gap: 6 }}>
                  <input
                    disabled={busy || (key === "share" && !config.cloud)}
                    type="checkbox"
                    checked={config[key]}
                    onChange={e => setConfig({ ...config, [key]: e.target.checked })}
                  />
                  {["允许联网搜索公开资料（独立授权）", "允许云端模型回答（独立授权）", "另行允许向云端共享历史、设备状态、源码、日志与附件"][i]}
                </label>
              ))}
              <div className="rb-card" style={{ padding: 8, gap: 6 }}>
                <strong style={{ fontSize: 11.5 }}>技术研究搜索引擎（可选，默认免密钥回退）</strong>
                <div className="rb-row" style={{ gap: 6 }}>
                  <input
                    className="rb-input"
                    style={{ flex: 1 }}
                    placeholder="自建 SearXNG HTTPS 地址（留空使用内置回退）"
                    value={searchUrl}
                    onChange={e => setSearchUrl(e.target.value)}
                  />
                  <button
                    type="button"
                    className="rb-mini-btn"
                    onClick={() => {
                      void client.saveAgentResearchConfig({ search_url: searchUrl.trim() })
                        .then(() => {
                          setError("");
                          setInfoMsg("已保存研究搜索引擎配置");
                        })
                        .catch(err => setError(String(err)));
                    }}
                  >
                    保存
                  </button>
                </div>
                {researchInfo && (
                  <div className="rb-muted" style={{ fontSize: 11 }}>
                    Tavily: {researchInfo.has_tavily_key ? "已配置" : "未配置"} · Brave: {researchInfo.has_brave_key ? "已配置" : "未配置"} · 离线索引 {data?.files ?? "—"} 文件
                  </div>
                )}
              </div>
            </div>
          )}

          <div className="rb-muted" style={{ fontSize: 10.5, borderTop: "1px solid var(--border-etched)", paddingTop: 6, display: "flex", justifyContent: "space-between" }}>
            <span>{config.cloud ? "云端推理(本次)" : "本地隐私优先"} · {config.web ? "联网检索(本次)" : "离线检索"}</span>
            <span className="rb-mono">索引 {data?.files ?? "—"}</span>
          </div>
        </div>
      )}

      <HubActionDialog dialog={dialog} />
    </div>
  );
}

export function Evidence({ client, extra, go }: { client: ReBotClient; extra: AgentExtras; go: Props["go"] }) {
  const [j, setJob] = useState<AgentJob>();
  const [err, setErr] = useState("");
  const [savedNote, setSavedNote] = useState(false);

  useEffect(() => {
    if (!extra.job) return;
    let active = true, timer = 0;
    const tick = async () => {
      try {
        const v = await client.agentJob(extra.job!);
        if (active) {
          setJob(v);
          if (v.state === "running") timer = window.setTimeout(tick, 1200);
        }
      } catch (e) {
        if (active) setErr(String(e));
      }
    };
    void tick();
    return () => { active = false; clearTimeout(timer); };
  }, [client, extra.job]);

  return (
    <div className="hub-evidence">
      {!!extra.evidence?.length && <details className="rb-diagnostic-details">
        <summary>任务 {extra.run_id} · {extra.evidence.length} 条关联证据</summary>
        {extra.evidence.map((e, i) => <section key={i}>
          <strong>{e.ts ? new Date(e.ts * 1000).toLocaleTimeString() : ""} {e.event}</strong>
          <pre>{JSON.stringify(e.metrics, null, 2)}</pre>
        </section>)}
      </details>}
      {extra.plan && <div className="rb-muted">规划：{extra.plan.join(" → ")}</div>}
      {!!extra.tool_calls?.length && (
        <details>
          <summary>工具执行轨迹 · {extra.tool_calls.length} 次</summary>
          {extra.tool_calls.map((t, i) => (
            <div key={i} className={t.ok ? "rb-muted" : "rb-text-danger"} style={{ fontSize: 11.5 }}>
              {t.ok ? "✓" : "✕"} <span className="rb-mono">{t.tool}</span> — {t.summary}
            </div>
          ))}
        </details>
      )}
      {extra.research_error && <div className="rb-text-warn">{extra.research_error}</div>}
      <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
        {extra.title && (
          <button type="button" className="rb-mini-btn" onClick={() => go(extra.open_panel!, extra.topic!)}>
            打开 {extra.title} ↗
          </button>
        )}
        {extra.suggested_note && !savedNote && (
          <button
            type="button"
            className="rb-mini-btn"
            onClick={() => {
              void client.saveNote(extra.suggested_note!.category, extra.suggested_note!.body)
                .then(() => setSavedNote(true))
                .catch(e => setErr(String(e)));
            }}
          >
            保存到{extra.suggested_note.category}记忆
          </button>
        )}
        {savedNote && <span className="rb-pill rb-pill-ok" style={{ fontSize: 11 }}>已记入记忆</span>}
      </div>
      {!!extra.sources?.length && (
        <details>
          <summary>依据 · {extra.sources.length}</summary>
          {extra.sources.map((s, i) => (
            <div key={i}>
              {s.startsWith("https://") ? <a href={s} rel="noreferrer" target="_blank">{s}</a> : s}
            </div>
          ))}
        </details>
      )}
      {j && <DevJobCard client={client} job={j} onChange={setJob} onError={setErr} />}
      {err && <span className="rb-text-danger">{err}</span>}
    </div>
  );
}
