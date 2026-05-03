export type ProviderType = "openai" | "anthropic" | "gemini" | "openrouter";
export type MessageRole = "system" | "user" | "assistant" | "tool" | "internal";
export type MessageStatus = "pending" | "streaming" | "done" | "error" | "cancelled";
export type RunStatus = "running" | "waitingApproval" | "done" | "error" | "cancelled";
export type ToolCallStatus = "running" | "waitingApproval" | "done" | "error" | "cancelled";
export type TaskItemStatus = "todo" | "doing" | "done" | "cancelled";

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
  title?: string;
  status: "active";
  lastRunId: string;
  createdAt: string;
  updatedAt: string;
  items: TaskItem[];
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
    | "tasklist.updated"
    | "approval.requested"
    | "approval.resolved";
  conversationId: string;
  runId: string;
  messageId?: string;
  toolCallId?: string;
  delta?: string;
  message?: Message;
  run?: ChatRun;
  toolCall?: ToolCall;
  taskList?: TaskList;
  approval?: McpToolApprovalEvent;
}
