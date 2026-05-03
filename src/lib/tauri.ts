import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppRunEvent,
  ChatRun,
  Conversation,
  McpProfile,
  McpServerConfig,
  Message,
  ProviderConfig,
  ProviderConfigPayload,
  TaskList,
  ToolCall,
} from "./types";

export const commands = {
  listProviders: () => invoke<ProviderConfig[]>("provider_list_configs"),
  saveProvider: (payload: ProviderConfigPayload) => invoke<ProviderConfig>("provider_save_config", { payload }),
  validateProvider: (providerId: string) => invoke<string>("provider_validate_config", { providerId }),
  listConversations: () => invoke<Conversation[]>("conversation_list"),
  createConversation: (payload: Partial<Conversation>) => invoke<Conversation>("conversation_create", { payload }),
  updateConversation: (payload: Partial<Conversation> & { id: string }) =>
    invoke<Conversation>("conversation_update", { payload }),
  deleteConversation: (conversationId: string) => invoke<void>("conversation_delete", { conversationId }),
  showMainWindow: (conversationId?: string) =>
    invoke<void>("app_show_main_window", {
      payload: conversationId ? { conversationId } : null,
    }),
  hideQuickPanel: () => invoke<void>("app_hide_quick_panel"),
  listMessages: (conversationId: string) => invoke<Message[]>("message_list", { conversationId }),
  listRuns: (conversationId: string) => invoke<ChatRun[]>("conversation_runs", { conversationId }),
  listToolCalls: (conversationId: string) => invoke<ToolCall[]>("tool_call_list", { conversationId }),
  getTaskList: (conversationId: string) => invoke<TaskList | null>("task_list_get", { conversationId }),
  startRun: (payload: { conversationId: string; content: string }) =>
    invoke<{ run: ChatRun; userMessage: Message; assistantMessage: Message }>("chat_run_start", { payload }),
  cancelRun: (runId: string) => invoke<void>("chat_run_cancel", { runId }),
  startChat: (payload: { conversationId: string; content: string }) =>
    invoke<{ streamId: string; run: ChatRun; userMessage: Message; assistantMessage: Message }>("chat_stream_start", { payload }),
  cancelChat: (streamId: string) => invoke<void>("chat_stream_cancel", { streamId }),
  listMcpServers: () => invoke<McpServerConfig[]>("mcp_server_list"),
  saveMcpServer: (payload: McpServerConfig) => invoke<McpServerConfig>("mcp_server_save", { payload }),
  deleteMcpServer: (serverId: string) => invoke<void>("mcp_server_delete", { serverId }),
  startMcpServer: (serverId: string) => invoke<McpServerConfig>("mcp_server_start", { serverId }),
  stopMcpServer: (serverId: string) => invoke<McpServerConfig>("mcp_server_stop", { serverId }),
  refreshMcpServer: (serverId: string) => invoke<McpServerConfig>("mcp_server_refresh_capabilities", { serverId }),
  readMcpResource: (serverId: string, uri: string) => invoke<unknown>("mcp_resource_read", { serverId, uri }),
  getMcpPrompt: (serverId: string, name: string, args: unknown = {}) =>
    invoke<unknown>("mcp_prompt_get", { serverId, name, args }),
  respondMcpToolApproval: (approvalId: string, approved: boolean) =>
    invoke<void>("mcp_tool_approval_respond", { payload: { approvalId, approved } }),
  listMcpProfiles: () => invoke<McpProfile[]>("mcp_profile_list"),
  saveMcpProfile: (payload: McpProfile) => invoke<McpProfile>("mcp_profile_save", { payload }),
};

export function subscribeRunEvents(handler: (event: AppRunEvent) => void) {
  return listen<AppRunEvent>("app://run-event", (event) => handler(event.payload));
}

export function subscribeAppUiEvents(handlers: {
  onActivateConversation: (conversationId: string) => void;
  onShowMainWindow?: () => void;
  onFocusQuickPanel?: () => void;
  onThemeChanged?: (theme: "light" | "dark") => void;
  onConversationUpserted?: (conversation: Conversation) => void;
  onConversationDeleted?: (conversationId: string) => void;
}) {
  return Promise.all([
    listen<{ conversationId: string }>("app://activate-conversation", (event) =>
      handlers.onActivateConversation(event.payload.conversationId),
    ),
    listen("app://show-main-window", () => handlers.onShowMainWindow?.()),
    listen("app://focus-quick-panel", () => handlers.onFocusQuickPanel?.()),
    listen<{ theme: "light" | "dark" }>("app://theme-changed", (event) =>
      handlers.onThemeChanged?.(event.payload.theme),
    ),
    listen<Conversation>("app://conversation-upserted", (event) =>
      handlers.onConversationUpserted?.(event.payload),
    ),
    listen<{ conversationId: string }>("app://conversation-deleted", (event) =>
      handlers.onConversationDeleted?.(event.payload.conversationId),
    ),
  ]).then((unsubscribers) => () => unsubscribers.forEach((unsubscribe) => unsubscribe()));
}

export function subscribeMcpEvents(handlers: {
  onStatusChanged: () => void;
  onCapabilitiesChanged: (server: McpServerConfig) => void;
  onError: (event: unknown) => void;
}) {
  return Promise.all([
    listen("mcp://status-changed", () => handlers.onStatusChanged()),
    listen<McpServerConfig>("mcp://capabilities-changed", (event) => handlers.onCapabilitiesChanged(event.payload)),
    listen("mcp://error", (event) => handlers.onError(event.payload)),
  ]).then((unsubscribers) => () => unsubscribers.forEach((unsubscribe) => unsubscribe()));
}
