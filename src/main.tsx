import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { App } from "./App";
import { QuickPanelApp } from "./QuickPanelApp";
import "@ant-design/x-markdown/es/XMarkdown/index.css";
import "@ant-design/x-markdown/themes/light.css";
import "@ant-design/x-markdown/themes/dark.css";
import "./styles/globals.css";

const queryClient = new QueryClient();
const isQuickPanel = new URLSearchParams(window.location.search).has("quickPanel");

document.documentElement.classList.toggle("quick-panel-window", isQuickPanel);
document.body.classList.toggle("quick-panel-window", isQuickPanel);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      {isQuickPanel ? <QuickPanelApp /> : <App />}
    </QueryClientProvider>
  </React.StrictMode>,
);
