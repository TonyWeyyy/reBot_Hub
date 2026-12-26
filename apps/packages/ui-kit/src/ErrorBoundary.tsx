import React from "react";

export interface ErrorBoundaryProps {
  label?: string;
  resetKey?: string | number | null;
  compact?: boolean;
  fullPage?: boolean;
  children: React.ReactNode;
}

interface ErrorBoundaryState {
  error: Error | null;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    const label = this.props.label || "UI";
    console.error(`[ErrorBoundary] ${label}`, error, info.componentStack);
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps): void {
    if (this.state.error && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ error: null });
    }
  }

  private handleRetry = (): void => {
    this.setState({ error: null });
  };

  private handleReload = (): void => {
    if (typeof window !== "undefined") {
      window.location.reload();
    }
  };

  render(): React.ReactNode {
    const { error } = this.state;
    if (!error) return this.props.children;

    const label = this.props.label || "界面模块";
    const message = error?.message || String(error);

    if (this.props.fullPage) {
      return (
        <div
          role="alert"
          style={{
            minHeight: "100vh",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            padding: 24,
            background: "var(--bg, #f8fafc)",
            color: "var(--text, #0f172a)",
          }}
        >
          <div
            style={{
              maxWidth: 520,
              width: "100%",
              padding: 20,
              borderRadius: 12,
              border: "1px solid var(--border, #e2e8f0)",
              background: "var(--surface, #ffffff)",
              display: "flex",
              flexDirection: "column",
              gap: 12,
            }}
          >
            <strong style={{ color: "var(--danger, #dc2626)", fontSize: 15 }}>
              {label} 渲染异常
            </strong>
            <div className="rb-mono" style={{ fontSize: 12, wordBreak: "break-word", opacity: 0.85 }}>
              {message}
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button type="button" className="rb-btn" onClick={this.handleRetry}>
                重试渲染
              </button>
              <button type="button" className="rb-btn rb-btn-primary" onClick={this.handleReload}>
                刷新界面
              </button>
            </div>
          </div>
        </div>
      );
    }

    return (
      <div
        role="alert"
        style={{
          padding: this.props.compact ? "10px 12px" : 16,
          margin: this.props.compact ? "6px 0" : 12,
          borderRadius: 10,
          border: "1px solid var(--danger, #dc2626)",
          background: "var(--surface, #ffffff)",
          display: "flex",
          flexDirection: "column",
          gap: 8,
        }}
      >
        <strong style={{ color: "var(--danger, #dc2626)", fontSize: this.props.compact ? 12 : 13.5 }}>
          {label} 渲染异常（已隔离，不影响急停与对话）
        </strong>
        <div className="rb-mono" style={{ fontSize: 11.5, wordBreak: "break-word", opacity: 0.85 }}>
          {message}
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button type="button" className="rb-btn" onClick={this.handleRetry}>
            重试渲染
          </button>
        </div>
      </div>
    );
  }
}
