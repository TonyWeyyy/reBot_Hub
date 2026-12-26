import React from "react";
import ReactDOM from "react-dom/client";
import { ErrorBoundary } from "@rebot/ui-kit";
import { App } from "./App";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ErrorBoundary label="ReBot Hub 主界面" fullPage>
      <App />
    </ErrorBoundary>
  </React.StrictMode>
);
