import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import type {
  AppRunEvent,
  AgentDefinition,
  ChatRun,
  Conversation,
  ConversationSnapshot,
  ConversationUsageSummary,
  DocumentActivity,
  DocumentCollection,
  LibraryDocument,
  McpProfile,
  McpServerConfig,
  Message,
  OptionConfirmationEvent,
  OpenRouterCatalogRefreshResult,
  ProviderConfig,
  ProviderConfigPayload,
  SystemConfig,
  SystemRuntimeParamMeta,
  AiAssistGeneratePayload,
  AiAssistGenerateResult,
  TaskList,
  TraceNode,
  TraceSearchResult,
  ToolCall,
  SubagentRun,
} from "./types";

export const commands = {
  listProviders: () => invoke<ProviderConfig[]>("provider_list_configs"),
  saveProvider: (payload: ProviderConfigPayload) => invoke<ProviderConfig>("provider_save_config", { payload }),
  matchProviderModelConfigs: (payload: ProviderConfigPayload) =>
    invoke<ProviderConfig>("provider_match_model_configs", { payload }),
  validateProvider: (providerId: string) => invoke<string>("provider_validate_config", { providerId }),
  refreshOpenRouterCatalog: () => invoke<OpenRouterCatalogRefreshResult>("openrouter_catalog_refresh"),
  resetProviderModelOpenRouterDefaults: (providerId: string, modelId: string) =>
    invoke<ProviderConfig>("provider_reset_model_openrouter_defaults", { providerId, modelId }),
  getConversationUsageSummary: (conversationId: string) =>
    invoke<ConversationUsageSummary>("conversation_usage_summary", { conversationId }),
  getSystemConfig: () => invoke<SystemConfig>("system_config_get"),
  getSystemConfigMeta: () => invoke<SystemRuntimeParamMeta[]>("system_config_meta"),
  saveSystemConfig: (payload: SystemConfig) => invoke<SystemConfig>("system_config_save", { payload }),
  aiAssistGenerate: (payload: AiAssistGeneratePayload) =>
    invoke<AiAssistGenerateResult>("ai_assist_generate", { payload }),
  listAgents: () => invoke<AgentDefinition[]>("agent_list"),
  saveAgent: (payload: AgentDefinition) => invoke<AgentDefinition>("agent_save", { payload }),
  deleteAgent: (agentId: string) => invoke<void>("agent_delete", { agentId }),
  listConversations: () => invoke<Conversation[]>("conversation_list"),
  createConversation: (payload: Partial<Conversation>) => invoke<Conversation>("conversation_create", { payload }),
  updateConversation: (payload: Partial<Conversation> & { id: string }) =>
    invoke<Conversation>("conversation_update", { payload }),
  deleteConversation: (conversationId: string) => invoke<void>("conversation_delete", { conversationId }),
  rollbackConversation: (conversationId: string, messageId: string) =>
    invoke<ConversationSnapshot>("conversation_rollback", { conversationId, messageId }),
  branchConversation: (conversationId: string, messageId: string) =>
    invoke<ConversationSnapshot>("conversation_branch", { conversationId, messageId }),
  showMainWindow: (conversationId?: string) =>
    invoke<void>("app_show_main_window", {
      payload: conversationId ? { conversationId } : null,
    }),
  hideQuickPanel: () => invoke<void>("app_hide_quick_panel"),
  listMessages: (conversationId: string) => invoke<Message[]>("message_list", { conversationId }),
  listRuns: (conversationId: string) => invoke<ChatRun[]>("conversation_runs", { conversationId }),
  listToolCalls: (conversationId: string) => invoke<ToolCall[]>("tool_call_list", { conversationId }),
  listSubagentRuns: (conversationId: string) => invoke<SubagentRun[]>("subagent_run_list", { conversationId }),
  listOptionConfirmations: (conversationId: string) =>
    invoke<OptionConfirmationEvent[]>("option_confirmation_list", { conversationId }),
  getTaskList: (conversationId: string) => invoke<TaskList | null>("task_list_get", { conversationId }),
  listDocumentCollections: () => invoke<DocumentCollection[]>("document_collection_list"),
  saveDocumentCollection: (payload: { id?: string; name: string; description?: string }) =>
    invoke<DocumentCollection>("document_collection_save", { payload }),
  listDocuments: (collectionId: string) => invoke<LibraryDocument[]>("document_list", { collectionId }),
  getDocument: (documentId: string) => invoke<LibraryDocument | null>("document_get", { documentId }),
  saveDocument: (payload: {
    id?: string;
    collectionId: string;
    title: string;
    content?: string;
    summary?: string;
  }) => invoke<LibraryDocument>("document_save", { payload }),
  importDocument: (payload: { collectionId: string; path: string; title?: string; summary?: string }) =>
    invoke<LibraryDocument>("document_import", { payload }),
  deleteDocument: (documentId: string) => invoke<void>("document_delete", { documentId }),
  listDocumentActivities: (conversationId: string) =>
    invoke<DocumentActivity[]>("document_activity_list", { conversationId }),
  listTraceNodes: (conversationId: string) => invoke<TraceNode[]>("trace_node_list", { conversationId }),
  searchTraceNodes: (query: string, limit: number, offset: number) =>
    invoke<TraceSearchResult>("trace_node_search", { query, limit, offset }),
  retryMessage: (conversationId: string, messageId: string) =>
    invoke<{ run: ChatRun; userMessage: Message; assistantMessage: Message }>("message_retry", { conversationId, messageId }),
  startRun: (payload: { conversationId: string; content: string; agentId?: string }) =>
    invoke<{ run: ChatRun; userMessage: Message; assistantMessage: Message }>("chat_run_start", { payload }),
  cancelRun: (runId: string) => invoke<void>("chat_run_cancel", { runId }),
  startChat: (payload: { conversationId: string; content: string; agentId?: string }) =>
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
  respondOptionConfirmation: (payload: {
    confirmationId: string;
    selectedOptionId?: string;
    customValue?: string;
    cancelled: boolean;
  }) => invoke<void>("option_confirmation_respond", { payload }),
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
  onConversationSnapshot?: (snapshot: ConversationSnapshot) => void;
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
    listen<ConversationSnapshot>("app://conversation-snapshot", (event) =>
      handlers.onConversationSnapshot?.(event.payload),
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
