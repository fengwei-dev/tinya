export type ProviderType = "openai" | "anthropic" | "gemini" | "openrouter";
export type MessageRole = "system" | "user" | "assistant" | "tool" | "internal";
export type MessageStatus = "pending" | "streaming" | "done" | "error" | "cancelled";
export type RunStatus = "running" | "waitingApproval" | "done" | "error" | "cancelled";
export type ToolCallStatus = "running" | "waitingApproval" | "done" | "error" | "cancelled";
export type SubagentRunStatus = "queued" | "running" | "done" | "error" | "cancelled";
export type TaskItemStatus = "todo" | "doing" | "done" | "cancelled";
export type AgentToolAccess = "none" | "readOnly" | "all";

export interface ProviderConfig {
  id: string;
  providerType: ProviderType;
  label: string;
  baseUrl?: string;
  defaultModel: string;
  modelIds: string[];
  modelStates?: Record<string, boolean>;
  enabled: boolean;
  secretRef: string;
  apiKey?: string;
}

export interface ProviderConfigPayload extends ProviderConfig {
  apiKey?: string;
}

export interface ModelPreset {
  id: string;
  providerId: string;
  modelId: string;
  label: string;
  temperature: number;
  topP?: number;
  maxTokens?: number;
  supportsTools: boolean;
  supportsStreaming: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  systemPrompt?: string;
  providerId: string;
  modelId: string;
  temperature: number;
  topP?: number;
  maxTokens?: number;
  mcpProfileId?: string;
  quickPanelMcpEnabled?: boolean;
}

export interface Message {
  id: string;
  conversationId: string;
  runId?: string;
  sequence: number;
  role: MessageRole;
  content: string;
  status: MessageStatus;
  providerId: string;
  modelId: string;
  tokenUsage?: number;
  error?: string;
  turnBoundary?: boolean;
  toolIntro?: boolean;
}

export interface ChatRun {
  id: string;
  conversationId: string;
  status: RunStatus;
  currentAssistantMessageId?: string;
  createdAt: string;
  updatedAt: string;
  cancelledAt?: string;
  error?: string;
}

export interface ToolCall {
  id: string;
  runId: string;
  conversationId: string;
  messageId: string;
  serverId: string;
  serverName: string;
  toolName: string;
  status: ToolCallStatus;
  arguments: unknown;
  result?: string;
  error?: string;
  approvalId?: string;
  approvalStatus?: "pending" | "approved" | "rejected" | "cancelled";
  createdAt: string;
  updatedAt: string;
}

export interface SubagentRun {
  id: string;
  batchId: string;
  parentRunId: string;
  conversationId: string;
  messageId: string;
  name: string;
  kind?: "planner" | "reviewer" | "researcher" | "worker" | "agent";
  rolePrompt: string;
  task: string;
  contextSummary?: string;
  toolAccess: AgentToolAccess;
  status: SubagentRunStatus;
  dependsOn: string[];
  result?: string;
  error?: string;
  createdAt: string;
  startedAt?: string;
  finishedAt?: string;
}

export interface TaskItem {
  id: string;
  taskListId: string;
  conversationId: string;
  content: string;
  status: TaskItemStatus;
  position: number;
  createdAt: string;
  updatedAt: string;
}

export interface TaskList {
  id: string;
  conversationId: string;
  messageId?: string;
  title?: string;
  status: "active";
  lastRunId: string;
  createdAt: string;
  updatedAt: string;
  items: TaskItem[];
}

export interface DocumentCollection {
  id: string;
  name: string;
  description?: string;
  createdAt: string;
  updatedAt: string;
}

export interface LibraryDocument {
  id: string;
  collectionId: string;
  title: string;
  content: string;
  summary?: string;
  sourceType: string;
  sourcePath?: string;
  createdAt: string;
  updatedAt: string;
  deletedAt?: string;
}

export interface DocumentActivity {
  id: string;
  runId?: string;
  conversationId?: string;
  messageId?: string;
  source: "main" | "subagent" | string;
  subagentRunId?: string;
  subagentName?: string;
  action: "create_collection" | "create_document" | "update_document" | "delete_document" | string;
  status: "running" | "done" | "error" | "cancelled" | string;
  collectionId?: string;
  collectionName?: string;
  documentId?: string;
  documentTitle?: string;
  documentCreatedAt?: string;
  detail?: string;
  error?: string;
  createdAt: string;
  updatedAt: string;
}

export interface TraceNode {
  id: string;
  traceId: string;
  parentId?: string;
  conversationId: string;
  runId?: string;
  messageId?: string;
  relatedId?: string;
  nodeType: "run" | "model" | "tool" | "subagent" | "document" | "confirmation" | string;
  label: string;
  status: "running" | "waitingApproval" | "done" | "error" | "cancelled" | string;
  inputJson?: unknown;
  outputJson?: unknown;
  error?: string;
  metadataJson?: unknown;
  startedAt: string;
  finishedAt?: string;
}

export interface McpServerConfig {
  id: string;
  name: string;
  transport: "stdio" | "streamableHttp";
  command: string;
  args: string[];
  env: string[];
  url?: string;
  headers: Record<string, string>;
  enabled: boolean;
  status: "stopped" | "starting" | "running" | "error";
  lastError?: string;
  tools: McpToolSummary[];
  resources: McpResourceSummary[];
  prompts: McpPromptSummary[];
}

export interface McpProfile {
  id: string;
  name: string;
  serverIds: string[];
}

export interface AgentDefinition {
  id: string;
  slug: string;
  name: string;
  description?: string;
  prompt: string;
  toolAccess: AgentToolAccess;
  builtIn: boolean;
  enabled: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface McpToolSummary {
  name: string;
  title?: string;
  description?: string;
  inputSchema: unknown;
  readOnlyHint?: boolean;
  destructiveHint?: boolean;
  openWorldHint?: boolean;
}

export interface McpResourceSummary {
  uri: string;
  name: string;
  title?: string;
  description?: string;
  mimeType?: string;
}

export interface McpPromptSummary {
  name: string;
  title?: string;
  description?: string;
  arguments: Array<{ name: string; description?: string; required?: boolean }>;
}

export interface McpToolApprovalEvent {
  approvalId: string;
  runId: string;
  conversationId: string;
  messageId: string;
  toolCallId: string;
  serverId: string;
  serverName: string;
  toolName: string;
  arguments: unknown;
  reason: string;
}

export interface OptionConfirmationChoice {
  id: string;
  label: string;
  description?: string;
}

export interface OptionConfirmationEvent {
  confirmationId: string;
  runId: string;
  conversationId: string;
  messageId: string;
  source: "main" | "subagent";
  subagentRunId?: string;
  subagentName?: string;
  question: string;
  options: OptionConfirmationChoice[];
  allowCustom: boolean;
  createdAt: string;
  selectedOptionId?: string;
  label?: string;
  customValue?: string;
  cancelled?: boolean;
  resolvedAt?: string;
}

export interface AppRunEvent {
  eventType:
    | "message.created"
    | "message.delta"
    | "message.updated"
    | "run.started"
    | "run.updated"
    | "run.finished"
    | "tool.started"
    | "tool.updated"
    | "tool.finished"
    | "subagent.created"
    | "subagent.started"
    | "subagent.finished"
    | "subagent.error"
    | "subagent.cancelled"
    | "tasklist.updated"
    | "approval.requested"
    | "approval.resolved"
    | "option_confirmation.requested"
    | "option_confirmation.resolved"
    | "document_activity.upserted"
    | "trace_node.upserted";
  conversationId: string;
  runId: string;
  messageId?: string;
  toolCallId?: string;
  delta?: string;
  message?: Message;
  run?: ChatRun;
  toolCall?: ToolCall;
  taskList?: TaskList;
  subagentRun?: SubagentRun;
  documentActivity?: DocumentActivity;
  approval?: McpToolApprovalEvent;
  optionConfirmation?: OptionConfirmationEvent;
  traceNode?: TraceNode;
}

export interface ConversationSnapshot {
  conversation: Conversation;
  messages: Message[];
  runs: ChatRun[];
  toolCalls: ToolCall[];
  taskList?: TaskList;
  subagentRuns: SubagentRun[];
  traceNodes?: TraceNode[];
}

export interface TraceSearchRun {
  conversation: Conversation;
  nodes: TraceNode[];
}

export interface TraceSearchResult {
  items: TraceSearchRun[];
  total: number;
  limit: number;
  offset: number;
}
