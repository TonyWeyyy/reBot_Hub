import React, { useEffect, useMemo, useState } from "react";
import { Activity, Check, Cpu, ExternalLink, KeyRound, RefreshCw, Sparkles, Trash2 } from "lucide-react";
import type { HubStateSnapshot, LLMModelItem, LLMProviderItem, ReBotClient } from "@rebot/protocol-sdk";

interface ModelCatalogSettingsCardProps {
  client: ReBotClient;
  models: LLMModelItem[];
  providers: LLMProviderItem[];
  activeBackend: string;
  llmStatus?: HubStateSnapshot["llm"];
  onRefreshModels: (forceLocalProbe?: boolean) => Promise<void>;
  focusProviderId?: string | null;
  focusNonce?: number;
  externalNotice?: string;
}

const PRICING_BADGE_CLS: Record<string, string> = {
  离线免费: "rb-pill-ok",
  本地免费: "rb-pill-ok",
  含免费额度: "rb-pill-accent",
  低价付费: "rb-pill-warn",
  按量付费: "",
};

export const ModelCatalogSettingsCard: React.FC<ModelCatalogSettingsCardProps> = React.memo(
  ({
    client,
    models,
    providers,
    activeBackend,
    llmStatus,
    onRefreshModels,
    focusProviderId,
    focusNonce,
    externalNotice,
  }) => {
    const configurableProviders = useMemo(
      () => providers.filter((p) => p.provider_id !== "mock"),
      [providers]
    );
    const [selectedPid, setSelectedPid] = useState<string>("ollama");
    const [apiKeyDraft, setApiKeyDraft] = useState<string>("");
    const [baseUrlDraft, setBaseUrlDraft] = useState<string>("");
    const [customModelDraft, setCustomModelDraft] = useState<string>("");
    const [busy, setBusy] = useState<boolean>(false);
    const [notice, setNotice] = useState<string>("");
    const [testResult, setTestResult] = useState<{
      ok: boolean;
      label: string;
      latency_ms: number;
      detail: string;
    } | null>(null);

    const activeProviderObj = useMemo(
      () => configurableProviders.find((p) => p.provider_id === selectedPid) ?? configurableProviders[0] ?? null,
      [configurableProviders, selectedPid]
    );

    useEffect(() => {
      if (!activeProviderObj) return;
      setBaseUrlDraft(activeProviderObj.base_url || "");
      setCustomModelDraft(activeProviderObj.custom_model_id || "");
    }, [activeProviderObj?.provider_id, activeProviderObj?.base_url, activeProviderObj?.custom_model_id]);

    useEffect(() => {
      if (!focusProviderId) return;
      const found = configurableProviders.find((p) => p.provider_id === focusProviderId);
      if (!found) return;
      setSelectedPid(found.provider_id);
      setApiKeyDraft("");
      setBaseUrlDraft(found.base_url || "");
      setCustomModelDraft(found.custom_model_id || "");
      setTestResult(null);
      if (externalNotice) {
        setNotice(externalNotice);
      }
      if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
        window.requestAnimationFrame(() => {
          document.getElementById("rebot-model-catalog-card")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
        });
      }
    }, [focusProviderId, focusNonce, externalNotice, configurableProviders]);

    const selectProvider = (pid: string) => {
      setSelectedPid(pid);
      setApiKeyDraft("");
      const found = configurableProviders.find((p) => p.provider_id === pid);
      setBaseUrlDraft(found?.base_url || "");
      setCustomModelDraft(found?.custom_model_id || "");
      setNotice("");
      setTestResult(null);
    };

    const handleSave = async (clearKey = false) => {
      if (!activeProviderObj) return;
      setBusy(true);
      setNotice("");
      try {
        const isLocalOrCustom =
          activeProviderObj.provider_id === "local_vllm" ||
          activeProviderObj.provider_id === "ollama" ||
          activeProviderObj.provider_id === "custom_openai";
        const res = await client.configureModelProvider({
          provider_id: activeProviderObj.provider_id,
          api_key: clearKey ? undefined : apiKeyDraft.trim() || undefined,
          base_url: isLocalOrCustom ? baseUrlDraft.trim() : undefined,
          model_id: isLocalOrCustom ? customModelDraft.trim() : undefined,
          clear_key: clearKey,
        });
        setApiKeyDraft("");
        await onRefreshModels();
        setNotice(
          clearKey
            ? `已清除 ${activeProviderObj.provider} 的本地密钥（仍可读取环境变量）。`
            : `已安全保存 ${activeProviderObj.provider} 配置（~/.config/rebot_hub/llm_keys.json, 权限 0600，当前状态=${
                res.configured ? "已就绪" : "待填 Key"
              }）。`
        );
      } catch (err) {
        setNotice(`保存失败: ${String(err)}`);
      } finally {
        setBusy(false);
      }
    };

    const handleTestModel = async (backendId: string) => {
      setBusy(true);
      setTestResult(null);
      try {
        const res = await client.testModelBackend(backendId);
        setTestResult({
          ok: res.ok,
          label: res.label,
          latency_ms: res.latency_ms,
          detail: res.ok ? `连通正常 (${res.latency_ms} ms) · ${res.reply_preview}` : res.error,
        });
      } catch (err) {
        setTestResult({ ok: false, label: backendId, latency_ms: 0, detail: String(err) });
      } finally {
        setBusy(false);
      }
    };

    const readyCount = providers.filter((p) => p.configured).length;
    const ollamaHealthy = Boolean(llmStatus?.ollama_healthy);
    const ollamaModels = llmStatus?.ollama_models ?? [];

    return (
      <div className="rb-card" id="rebot-model-catalog-card">
        <div className="rb-card-head">
          <span className="rb-card-title">
            <Cpu size={14} className="rb-text-accent" />
            模型运行时与多厂商配置（{models.length} 模型 · {readyCount} 个来源就绪）
          </span>
          <button
            className="rb-mini-btn"
            onClick={() => void onRefreshModels(true)}
            disabled={busy}
            title="立即重新探测本地 Ollama (11434) 与 vLLM (8000) 已安装模型"
          >
            <RefreshCw size={11} className={busy ? "rb-spin" : ""} />
            刷新本地模型
          </button>
        </div>

        <div
          className="rb-row"
          style={{
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: 8,
            padding: "8px 10px",
            borderRadius: "var(--r-sm)",
            background: "var(--bg-well)",
            border: "1px solid var(--border-etched)",
            fontSize: 11.5,
          }}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <span
              className="rb-model-dot"
              style={{ background: ollamaHealthy ? "var(--ok)" : "var(--warn)" }}
            />
            <strong>RTX 4090 D 本地 Ollama (11434)</strong>
            <span className="rb-muted">
              {ollamaHealthy
                ? ollamaModels.length > 0
                  ? `已挂载 ${ollamaModels.join("、")}`
                  : "在线（暂无模型，请先 ollama pull）"
                : "未检测到运行中的 Ollama"}
            </span>
          </span>
          <span className="rb-mono rb-muted" style={{ fontSize: 10.5 }}>
            当前推理：{llmStatus?.live_llm_ready ? llmStatus.effective_label || llmStatus.active_label : "离线确定性兜底"}
          </span>
        </div>

        <div className="rb-muted" style={{ fontSize: 11.5, lineHeight: 1.55 }}>
          <strong style={{ color: "var(--text)" }}>本地优先 + 云端热备：</strong>
          已亮 <span style={{ color: "var(--ok)", fontWeight: 600 }}>● 绿点</span> 的来源立即可用（推荐优先使用本地 Ollama `qwen3:14b`，零费用免网且支持原生多步 Tool Calling）。
        </div>

        {/* Provider selector pills */}
        <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
          {configurableProviders.map((p) => {
            const isSel = activeProviderObj?.provider_id === p.provider_id;
            return (
              <button
                key={p.provider_id}
                type="button"
                className={`rb-chip ${isSel ? "active" : ""}`}
                onClick={() => selectProvider(p.provider_id)}
                title={`${p.provider} · ${p.pricing_tier || "按量付费"} · ${p.models.length} 个模型`}
              >
                <span
                  className="rb-model-dot"
                  style={{ background: p.configured ? "var(--ok)" : "var(--muted)", opacity: p.configured ? 1 : 0.38 }}
                />
                <span>{p.provider}</span>
                <span className="rb-mono rb-muted" style={{ fontSize: 9.5 }}>
                  {p.pricing_tier === "本地免费"
                    ? "本地"
                    : p.pricing_tier === "含免费额度"
                    ? "免费额"
                    : p.pricing_tier === "低价付费"
                    ? "低价"
                    : "付费"}
                </span>
              </button>
            );
          })}
        </div>

        {activeProviderObj && (
          <div
            className="rb-stack"
            style={{
              gap: 10,
              padding: 12,
              borderRadius: "var(--r-sm)",
              background: "var(--bg-well)",
              border: "1px solid var(--border-etched)",
            }}
          >
            <div className="rb-row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <strong style={{ fontSize: 13 }}>{activeProviderObj.provider}</strong>
                {activeProviderObj.pricing_tier && (
                  <span className={`rb-pill ${PRICING_BADGE_CLS[activeProviderObj.pricing_tier] || ""}`}>
                    {activeProviderObj.pricing_tier}
                  </span>
                )}
                <span className={`rb-pill rb-mono ${activeProviderObj.configured ? "rb-pill-ok" : ""}`}>
                  {activeProviderObj.configured
                    ? activeProviderObj.key_preview
                      ? `已配置 (${activeProviderObj.key_preview})`
                      : "本地服务已连接"
                    : "待配置 Key"}
                </span>
              </div>
              <div className="rb-row" style={{ gap: 8 }}>
                {activeProviderObj.console_url && (
                  <a
                    href={activeProviderObj.console_url}
                    target="_blank"
                    rel="noreferrer"
                    className="rb-mini-btn"
                    style={{ textDecoration: "none" }}
                  >
                    <ExternalLink size={11} />
                    官方控制台
                  </a>
                )}
                {activeProviderObj.env_vars.length > 0 && (
                  <span className="rb-mono rb-muted" style={{ fontSize: 10.5 }}>
                    {activeProviderObj.env_vars.join(" / ")}
                  </span>
                )}
              </div>
            </div>

            {activeProviderObj.how_to_use && (
              <div style={{ fontSize: 11.5, color: "var(--text-2)" }}>
                使用方式：{activeProviderObj.how_to_use}
              </div>
            )}

            {/* Clickable models under this provider + 1-click live connectivity test */}
            <div className="rb-row" style={{ gap: 6, flexWrap: "wrap" }}>
              {models
                .filter((m) => m.provider_id === activeProviderObj.provider_id)
                .map((m) => {
                  const isAct = m.id === activeBackend;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={`rb-btn ${isAct ? "rb-btn-primary" : ""}`}
                      style={{ fontSize: 11.5, padding: "5px 9px" }}
                      onClick={async () => {
                        const res = await client.setAgentBackend(m.id);
                        await onRefreshModels();
                        const effId = res?.llm?.effective_backend || "";
                        const effLabel = res?.llm?.effective_label || res?.llm?.active_label || effId;
                        if (effId && effId !== m.id && !m.configured) {
                          setNotice(
                            `已记录偏好「${m.label}」，但当前尚未配置 API Key（或本地服务未启动），实际仍回退使用「${effLabel}」；请在下方保存配置后自动生效。`
                          );
                        } else {
                          setNotice(`已切换 ReBot Agent 主模型为 ${m.label} (${m.model_id})。`);
                        }
                      }}
                      title={`${m.description}\nAPI Model ID: ${m.model_id}`}
                    >
                      {isAct ? <Check size={12} /> : <Sparkles size={11} />}
                      <span>{m.label}</span>
                      <span className="rb-mono" style={{ fontSize: 10, opacity: 0.72 }}>
                        {m.context_window}
                      </span>
                    </button>
                  );
                })}
              {activeProviderObj.models[0] && (
                <button
                  type="button"
                  className="rb-btn rb-btn-ok"
                  style={{ fontSize: 11.5, padding: "5px 9px" }}
                  disabled={busy}
                  onClick={() => {
                    const activeUnderProvider = activeProviderObj.models.find((m) => m.id === activeBackend);
                    void handleTestModel(activeUnderProvider?.id || activeProviderObj.models[0].id);
                  }}
                  title="向该厂商发送一条极简 ping 请求测试真实连通性与延迟"
                >
                  <Activity size={12} />
                  {busy ? "测试中..." : "测试连通性"}
                </button>
              )}
            </div>

            {/* API Key & Custom Endpoint form */}
            <div className="rb-row" style={{ gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              {activeProviderObj.provider_id !== "local_vllm" && activeProviderObj.provider_id !== "ollama" && (
                <input
                  type="password"
                  className="rb-input rb-mono"
                  style={{ flex: "1 1 240px" }}
                  placeholder={`输入 ${activeProviderObj.provider} API Key（留空保持不变）`}
                  value={apiKeyDraft}
                  onChange={(e) => setApiKeyDraft(e.target.value)}
                />
              )}

              {(activeProviderObj.provider_id === "local_vllm" ||
                activeProviderObj.provider_id === "ollama" ||
                activeProviderObj.provider_id === "custom_openai") && (
                <>
                  <input
                    type="text"
                    className="rb-input rb-mono"
                    style={{ flex: "1 1 210px" }}
                    placeholder="OpenAI 兼容 Base URL (如 http://127.0.0.1:8000/v1)"
                    value={baseUrlDraft}
                    onChange={(e) => setBaseUrlDraft(e.target.value)}
                  />
                  <input
                    type="text"
                    className="rb-input rb-mono"
                    style={{ flex: "1 1 180px" }}
                    placeholder="Model ID (如 Qwen/Qwen3-VL-32B-Instruct-AWQ)"
                    value={customModelDraft}
                    onChange={(e) => setCustomModelDraft(e.target.value)}
                  />
                </>
              )}

              <button
                type="button"
                className="rb-btn rb-btn-primary"
                disabled={busy}
                onClick={() => void handleSave(false)}
              >
                <KeyRound size={12} />
                保存配置
              </button>
              {activeProviderObj.key_preview && (
                <button
                  type="button"
                  className="rb-btn rb-btn-danger"
                  disabled={busy}
                  onClick={() => void handleSave(true)}
                  title="删除保存在本地配置文件中的该厂商密钥"
                >
                  <Trash2 size={12} />
                  清除密钥
                </button>
              )}
            </div>

            {testResult && (
              <div
                className="rb-mono"
                style={{
                  fontSize: 11.5,
                  padding: "6px 9px",
                  borderRadius: "var(--r-xs)",
                  background: testResult.ok ? "var(--ok-soft)" : "var(--danger-soft)",
                  color: testResult.ok ? "var(--ok)" : "var(--danger)",
                  border: `1px solid ${testResult.ok ? "var(--ok-border)" : "var(--danger-border)"}`,
                }}
              >
                [{testResult.label}] {testResult.detail}
              </div>
            )}
          </div>
        )}

        {notice && (
          <div className="rb-mono" style={{ fontSize: 11.5, color: "var(--accent)" }}>
            {notice}
          </div>
        )}
      </div>
    );
  }
);
