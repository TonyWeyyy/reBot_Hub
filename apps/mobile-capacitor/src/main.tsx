import React from "react";
import ReactDOM from "react-dom/client";
import { MobileApp } from "./App";
import "./styles.css";

if (typeof window !== "undefined" && "serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js", { scope: "./" }).catch(() => {
      /* Service worker requires HTTPS or localhost on some browsers; standalone manifest still works */
    });
  });
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <MobileApp />
  </React.StrictMode>
);
