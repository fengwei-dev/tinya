import { memo, type MouseEvent, useEffect, useMemo, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import * as Tooltip from "@radix-ui/react-tooltip";
import { XMarkdown } from "@ant-design/x-markdown";
import { emit } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Tree, type NodeRendererProps } from "react-arborist";
import {
  Bot,
  BrainCircuit,
  ChevronDown,
  ChevronRight,
  CheckCircle2,
  CircleStop,
  Activity,
  ArrowLeft,
  Gauge,
  Copy,
  MessageSquarePlus,
  Moon,
  Plus,
  Power,
  Pencil,
  RefreshCw,
  Send,
  Server,
  Settings2,
  Sparkles,
  Sun,
  Trash2,
  Cloud,
  ExternalLink,
  FileText,
  ListTodo,
  Wrench,
  X,
} from "lucide-react";
import { useMutation, useQueries, useQuery } from "@tanstack/react-query";
import { StickToBottom } from "use-stick-to-bottom";
import { useShallow } from "zustand/react/shallow";
import { Button } from "./components/Button";
import { AgentMentionMenu } from "./components/AgentMentionMenu";
import { ChatViewport } from "./components/ChatViewport";
import { MessageActions } from "./components/MessageActions";
import { MessageBubble } from "./components/MessageBubble";
import { Select } from "./components/Select";
import { cn } from "./lib/cn";
import {
  applyAgentMention,
  filterAgentMentionOptions,
  getAgentMentionQuery,
  removeActiveAgentMention,
  resolveMentionedAgent,
  stripFirstAgentMention,
} from "./lib/agentMentions";
import { commands, subscribeAppUiEvents, subscribeMcpEvents } from "./lib/tauri";
import { subscribeBufferedRunEvents } from "./lib/runEventBuffer";
import { useAppStore } from "./lib/store";
import type {
  AgentDefinition,
  AiAssistGeneratePayload,
  Conversation,
  ConversationSnapshot,
  DocumentActivity,
  DocumentCollection,
  LibraryDocument,
  McpServerConfig,
  McpToolApprovalEvent,
  Message,
  OptionConfirmationEvent,
  ProviderConfig,
  ProviderConfigPayload,
  ProviderModelConfig,
  ProviderModelParams,
  ProviderType,
  SystemConfig,
  SystemRuntimeParamMeta,
  SubagentRun,
  TaskList,
  TraceNode,
  ToolCall,
} from "./lib/types";

function formatTime(value: string) {
  return new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" }).format(new Date(value));
}

function formatDateTime(value: string) {
  return new Intl.DateTimeFormat(undefined, {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(value));
}

function compactId(value?: string, head = 8, tail = 5) {
  if (!value) return "";
  if (value.length <= head + tail + 3) return value;
  return `${value.slice(0, head)}...${value.slice(-tail)}`;
}

function TooltipText({
  value,
  children,
  className,
}: {
  value?: string | null;
  children: React.ReactNode;
  className?: string;
}) {
  if (!value) return <span className={className}>{children}</span>;
  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span className={className}>{children}</span>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            side="top"
            sideOffset={6}
            className="z-[100] max-w-[420px] rounded-md border border-border/70 bg-panel-strong px-2 py-1 text-xs leading-5 text-foreground shadow-xl"
          >
            <span className="break-all">{value}</span>
            <Tooltip.Arrow className="fill-panel-strong" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

function CompactIdText({
  value,
  head = 8,
  tail = 5,
  className,
}: {
  value?: string | null;
  head?: number;
  tail?: number;
  className?: string;
}) {
  return (
    <TooltipText value={value} className={cn("block min-w-0 truncate", className)}>
      {compactId(value ?? undefined, head, tail)}
    </TooltipText>
  );
}

function parseCommandArgs(value: string) {
  const matches = value.match(/"([^"]*)"|'([^']*)'|[^\s]+/g) ?? [];
  return matches
    .map((item) => item.trim().replace(/^"|"$/g, "").replace(/^'|'$/g, ""))
    .filter(Boolean);
}

function beginWindowDrag(event: MouseEvent<HTMLElement>) {
  if (event.button !== 0) return;
  event.preventDefault();
  void getCurrentWindow().startDragging();
}

function sortQuickConversations(items: Conversation[]) {
  return [...items].sort((left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt));
}

const EMPTY_MESSAGE_IDS: string[] = [];
const EMPTY_TOOL_CALLS: ToolCall[] = [];
const EMPTY_SUBAGENT_RUNS: SubagentRun[] = [];
const EMPTY_DOCUMENT_ACTIVITIES: DocumentActivity[] = [];
const EMPTY_OPTION_CONFIRMATIONS: OptionConfirmationEvent[] = [];
const EMPTY_TRACE_NODES: TraceNode[] = [];
const MESSAGE_CARD_WIDTH_CLASS = "w-full max-w-[min(86%,42rem)]";
const NEW_CHAT_DRAFT_ID = "__new_chat__";
type DocumentPreviewTarget = {
  documentId?: string;
  title: string;
  collectionName?: string;
  deleted?: boolean;
};
type DocumentLibraryFocus = {
  collectionId?: string;
  documentId?: string;
  focusKey: number;
};
const BUILTIN_TOOL_ITEMS = [
  {
    key: "update_task_list",
    label: "update_task_list",
    detail: "创建或替换当前会话的任务清单，仅用于助手自己的多步骤执行工作。",
  },
  {
    key: "delegate_subagents",
    label: "delegate_subagents",
    detail: "启动一个或多个临时子智能体，用隔离上下文并行或依赖式完成复杂任务。",
  },
  {
    key: "confirm_options",
    label: "confirm_options",
    detail: "向用户展示选项确认，等待选择预设选项或输入自定义答案后继续执行。",
  },
  {
    key: "document_library",
    label: "document_library",
    detail: "检索、读取、创建、更新和删除本地文档库中的文档合集与文档。",
  },
];
const BUILTIN_TOOL_TOOLTIP = "由应用运行时提供，不属于外部 MCP 服务器。";

function AnimatedTitle({ value, className }: { value: string; className?: string }) {
  return (
    <span key={value} className={cn("block animate-title-fade truncate leading-inherit", className)}>
      {value}
    </span>
  );
}

const tokenNumberFormatter = new Intl.NumberFormat(undefined);

function formatTokenCount(value: number) {
  return tokenNumberFormatter.format(value);
}

function estimateTextTokens(content: string) {
  const chars = Array.from(content).length;
  const words = content.split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.ceil(Math.max(chars / 3.6, words * 1.35)));
}

function estimateMessagesTokens(messages: Message[], conversation?: Conversation) {
  const systemTokens = conversation?.systemPrompt ? estimateTextTokens(conversation.systemPrompt) + 6 : 0;
  return messages.reduce((total, message) => total + estimateTextTokens(message.content) + 6, systemTokens);
}

function LlmUsageIndicator({
  conversation,
  messages,
  providers,
}: {
  conversation?: Conversation;
  messages: Message[];
  providers: ProviderConfig[];
}) {
  const usageQuery = useQuery({
    queryKey: ["conversation-usage", conversation?.id],
    enabled: Boolean(conversation?.id),
    queryFn: () => commands.getConversationUsageSummary(conversation!.id),
    refetchInterval: 5000,
  });
  const usage = usageQuery.data;
  if (!conversation) return null;
  const provider = providers.find((item) => item.id === conversation.providerId);
  const modelConfig = provider ? providerModelConfig(provider, conversation.modelId) : undefined;
  const contextLength = modelConfig?.contextLength ?? 128_000;
  const estimatedContextTokens = estimateMessagesTokens(messages, conversation);
  const contextTokens = usage?.latestInputTokens ?? estimatedContextTokens;
  const contextPercent = Math.min(999, Math.round((contextTokens / contextLength) * 1000) / 10);

  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span
            className="grid size-6 shrink-0 place-items-center rounded-full text-muted-foreground"
            aria-label="当前 LLM usage"
          >
            <Gauge className="size-3.5" />
          </span>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            side="bottom"
            align="start"
            sideOffset={8}
            className="z-[100] w-64 rounded-lg border border-border/70 bg-panel-strong p-3 text-xs leading-5 text-foreground shadow-xl"
          >
            <div className="mb-2 font-semibold">LLM usage</div>
            <div className="space-y-1 text-muted-foreground">
              <div className="flex justify-between gap-3">
                <span>模型</span>
                <span className="min-w-0 truncate text-right text-foreground">{conversation.modelId}</span>
              </div>
              <div className="flex justify-between gap-3">
                <span>输入 tokens</span>
                <span className="font-medium text-foreground">{formatTokenCount(usage?.inputTokens ?? 0)}</span>
              </div>
              <div className="flex justify-between gap-3">
                <span>输出 tokens</span>
                <span className="font-medium text-foreground">{formatTokenCount(usage?.outputTokens ?? 0)}</span>
              </div>
              <div className="flex justify-between gap-3">
                <span>累计 tokens</span>
                <span className="font-medium text-foreground">{formatTokenCount(usage?.totalTokens ?? 0)}</span>
              </div>
              <div className="flex justify-between gap-3">
                <span>上下文占用</span>
                <span className="text-foreground">
                  {contextPercent.toFixed(1)}% · {formatTokenCount(contextTokens)}/{formatTokenCount(contextLength)}
                </span>
              </div>
              {(usage?.missingUsageCount ?? 0) > 0 && (
                <div className="pt-1 text-[11px] text-muted-foreground">
                  {usage?.missingUsageCount} 次调用未返回真实用量。
                </div>
              )}
            </div>
            <Tooltip.Arrow className="fill-panel-strong" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

export function App() {
  const theme = useAppStore((state) => state.theme);
  const conversations = useAppStore((state) => state.conversations);
  const providers = useAppStore((state) => state.providers);
  const agents = useAppStore((state) => state.agents);
  const mcpServers = useAppStore((state) => state.mcpServers);
  const activeConversationId = useAppStore((state) => state.activeConversationId);
  const activeRunIdByConversationId = useAppStore((state) => state.activeRunIdByConversationId);
  const runsById = useAppStore((state) => state.runsById);
  const pendingCancellationByRunId = useAppStore((state) => state.pendingCancellationByRunId);
  const approvalsByConversationId = useAppStore((state) => state.approvalsByConversationId);
  const optionConfirmationsByConversationId = useAppStore((state) => state.optionConfirmationsByConversationId);
  const messagesById = useAppStore((state) => state.messagesById);
  const messageIdsByConversationId = useAppStore((state) => state.messageIdsByConversationId);
  const traceNodesByConversationId = useAppStore((state) => state.traceNodesByConversationId);
  const setTheme = useAppStore((state) => state.setTheme);
  const hydrate = useAppStore((state) => state.hydrate);
  const setActiveConversation = useAppStore((state) => state.setActiveConversation);
  const setConversationDraft = useAppStore((state) => state.setConversationDraft);
  const clearConversationDraft = useAppStore((state) => state.clearConversationDraft);
  const setConversationDraftModel = useAppStore((state) => state.setConversationDraftModel);
  const clearConversationDraftModel = useAppStore((state) => state.clearConversationDraftModel);
  const setMessages = useAppStore((state) => state.setMessages);
  const upsertMessages = useAppStore((state) => state.upsertMessages);
  const setRuns = useAppStore((state) => state.setRuns);
  const setToolCalls = useAppStore((state) => state.setToolCalls);
  const setSubagentRuns = useAppStore((state) => state.setSubagentRuns);
  const setDocumentActivities = useAppStore((state) => state.setDocumentActivities);
  const setTraceNodes = useAppStore((state) => state.setTraceNodes);
  const setOptionConfirmations = useAppStore((state) => state.setOptionConfirmations);
  const setTaskList = useAppStore((state) => state.setTaskList);
  const upsertConversation = useAppStore((state) => state.upsertConversation);
  const removeConversation = useAppStore((state) => state.removeConversation);
  const upsertProvider = useAppStore((state) => state.upsertProvider);
  const upsertAgent = useAppStore((state) => state.upsertAgent);
  const removeAgent = useAppStore((state) => state.removeAgent);
  const upsertMcpServer = useAppStore((state) => state.upsertMcpServer);
  const removeMcpServer = useAppStore((state) => state.removeMcpServer);
  const upsertRun = useAppStore((state) => state.upsertRun);
  const requestRunCancellation = useAppStore((state) => state.requestRunCancellation);
  const resolveRunCancellation = useAppStore((state) => state.resolveRunCancellation);
  const appendDeltaBatch = useAppStore((state) => state.appendDeltaBatch);
  const applyRunEvent = useAppStore((state) => state.applyRunEvent);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [systemConfigDirty, setSystemConfigDirty] = useState(false);
  const [pendingSettingsClose, setPendingSettingsClose] = useState(false);
  const [isComposingNewChat, setIsComposingNewChat] = useState(false);
  const [renamingConversationId, setRenamingConversationId] = useState<string | undefined>();
  const [renameDraft, setRenameDraft] = useState("");
  const [agentMentionIndex, setAgentMentionIndex] = useState(0);
  const [agentMentionMenuOpen, setAgentMentionMenuOpen] = useState(false);
  const [activeDraftAgentId, setActiveDraftAgentId] = useState<string | undefined>();
  const [forceScrollKey, setForceScrollKey] = useState(0);
  const [rightPanelView, setRightPanelView] = useState<"tasks" | "subagents" | "documents">("tasks");
  const [mainView, setMainView] = useState<"chat" | "documents">("chat");
  const [documentPreview, setDocumentPreview] = useState<DocumentPreviewTarget | undefined>();
  const [documentLibraryFocus, setDocumentLibraryFocus] = useState<DocumentLibraryFocus | undefined>();
  const [chatAiPreview, setChatAiPreview] = useState<AiPreviewState | undefined>();
  const [chatAiLoading, setChatAiLoading] = useState(false);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const agentMentionContainerRef = useRef<HTMLDivElement | null>(null);
  const [taskListSidebarOpen, setTaskListSidebarOpen] = useState(
    typeof window === "undefined"
      ? true
      : window.localStorage.getItem("tinya:tasklist-sidebar") !== "closed",
  );

  const bootstrap = useQuery({
    queryKey: ["bootstrap"],
    queryFn: async () => {
      const [providersData, conversationsData, serversData, agentsData] = await Promise.all([
        commands.listProviders(),
        commands.listConversations(),
        commands.listMcpServers(),
        commands.listAgents(),
      ]);
      return {
        providers: providersData,
        agents: agentsData,
        conversations: conversationsData,
        mcpServers: serversData,
        mcpProfiles: [],
      };
    },
  });

  useEffect(() => {
    if (bootstrap.data) hydrate(bootstrap.data);
  }, [bootstrap.data, hydrate]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    void emit("app://theme-changed", { theme });
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem("tinya:tasklist-sidebar", taskListSidebarOpen ? "open" : "closed");
  }, [taskListSidebarOpen]);

  useEffect(() => {
    let unsubscribe: (() => void) | undefined;
    let cancelled = false;
    void subscribeBufferedRunEvents({ applyRunEvent, appendDeltaBatch }).then((fn) => {
      if (cancelled) { fn(); } else { unsubscribe = fn; }
    });
    return () => { cancelled = true; unsubscribe?.(); };
  }, [appendDeltaBatch, applyRunEvent]);

  useEffect(() => {
    let unsubscribe: (() => void) | undefined;
    let cancelled = false;
    void subscribeAppUiEvents({
      onActivateConversation: (conversationId) => {
        void commands.listConversations().then((items) => {
          items.forEach(upsertConversation);
          setIsComposingNewChat(false);
          setActiveConversation(conversationId);
        });
      },
      onShowMainWindow: () => {
        setIsComposingNewChat(false);
      },
      onConversationUpserted: (conversation) => {
        upsertConversation(conversation);
      },
      onConversationSnapshot: (snapshot) => {
        upsertConversation(snapshot.conversation);
        setMessages(snapshot.conversation.id, snapshot.messages);
        setRuns(snapshot.conversation.id, snapshot.runs);
        setToolCalls(snapshot.conversation.id, snapshot.toolCalls);
        setTaskList(snapshot.conversation.id, snapshot.taskList);
        setSubagentRuns(snapshot.conversation.id, snapshot.subagentRuns);
        setTraceNodes(snapshot.conversation.id, snapshot.traceNodes ?? []);
      },
      onConversationDeleted: (conversationId) => {
        removeConversation(conversationId);
      },
    }).then((fn) => {
      if (cancelled) { fn(); } else { unsubscribe = fn; }
    });
    return () => { cancelled = true; unsubscribe?.(); };
  }, [
    removeConversation,
    setActiveConversation,
    setMessages,
    setRuns,
    setSubagentRuns,
    setTaskList,
    setToolCalls,
    setTraceNodes,
    upsertConversation,
  ]);

  useEffect(() => {
    let unsubscribe: (() => void) | undefined;
    let cancelled = false;
    void subscribeMcpEvents({
      onStatusChanged: () => {
        void commands.listMcpServers().then((servers) => servers.forEach(upsertMcpServer));
      },
      onCapabilitiesChanged: (server) => upsertMcpServer(server),
      onError: () => {
        void commands.listMcpServers().then((servers) => servers.forEach(upsertMcpServer));
      },
    }).then((fn) => {
      if (cancelled) { fn(); } else { unsubscribe = fn; }
    });
    return () => { cancelled = true; unsubscribe?.(); };
  }, [upsertMcpServer]);

  useEffect(() => {
    window.getSelection()?.removeAllRanges();
  }, [activeConversationId, isComposingNewChat]);

  const activeConversation = isComposingNewChat
    ? undefined
    : conversations.find((item) => item.id === activeConversationId);
  const draftConversationId = activeConversation?.id ?? NEW_CHAT_DRAFT_ID;
  const draft = useAppStore((state) => state.draftsByConversationId[draftConversationId] ?? "");
  const setDraft = (value: string | ((current: string) => string), conversationId = draftConversationId) => {
    const current = useAppStore.getState().draftsByConversationId[conversationId] ?? "";
    setConversationDraft(conversationId, typeof value === "function" ? value(current) : value);
  };
  const activeMessageIds = useAppStore(
    useShallow((state) =>
      activeConversation?.id ? (state.messageIdsByConversationId[activeConversation.id] ?? EMPTY_MESSAGE_IDS) : EMPTY_MESSAGE_IDS,
    ),
  );
  const activeMessages = useMemo(
    () => activeMessageIds.map((messageId) => messagesById[messageId]).filter((message): message is Message => Boolean(message)),
    [activeMessageIds, messagesById],
  );
  const hasLoadedActiveMessages = useAppStore((state) =>
    activeConversationId ? Object.prototype.hasOwnProperty.call(state.messageIdsByConversationId, activeConversationId) : false,
  );
  const activeTaskList = useAppStore((state) =>
    activeConversation?.id
      ? withTaskItems(state.taskListByConversationId[activeConversation.id])
      : undefined,
  );
  const activeTaskListAnchorId = useAppStore((state) =>
    activeConversation?.id && activeTaskList
      ? getTaskListAnchorMessageId(
          state.messageIdsByConversationId[activeConversation.id] ?? EMPTY_MESSAGE_IDS,
          state.messagesById,
          activeTaskList,
        )
      : undefined,
  );
  const activeSubagentRuns = useAppStore(
    useShallow((state) =>
      activeConversation?.id ? (state.subagentRunsByConversationId[activeConversation.id] ?? EMPTY_SUBAGENT_RUNS) : EMPTY_SUBAGENT_RUNS,
    ),
  );
  const activeDocumentActivities = useAppStore(
    useShallow((state) =>
      activeConversation?.id
        ? (state.documentActivitiesByConversationId[activeConversation.id] ?? EMPTY_DOCUMENT_ACTIVITIES)
        : EMPTY_DOCUMENT_ACTIVITIES,
    ),
  );
  const activeOptionConfirmations = activeConversation?.id
    ? (optionConfirmationsByConversationId[activeConversation.id] ?? EMPTY_OPTION_CONFIRMATIONS)
    : EMPTY_OPTION_CONFIRMATIONS;
  const activeOptionConfirmation = activeConversation?.id
    ? activeOptionConfirmations[0]
    : undefined;
  const activeApproval = activeConversation?.id ? approvalsByConversationId[activeConversation.id]?.[0] : undefined;
  const isDocumentLibraryView = mainView === "documents";

  useEffect(() => {
    if (!activeConversationId) return;
    if (!hasLoadedActiveMessages) {
      void commands.listMessages(activeConversationId).then((items) => setMessages(activeConversationId, items));
    }
    void commands.listRuns(activeConversationId).then((items) => setRuns(activeConversationId, items));
    void commands.listToolCalls(activeConversationId).then((items) => setToolCalls(activeConversationId, items));
    void commands.listSubagentRuns(activeConversationId).then((items) => setSubagentRuns(activeConversationId, items));
    void commands.listDocumentActivities(activeConversationId).then((items) =>
      setDocumentActivities(activeConversationId, items),
    );
    void commands.listOptionConfirmations(activeConversationId).then((items) =>
      setOptionConfirmations(activeConversationId, items),
    );
    void commands.listTraceNodes(activeConversationId).then((items) => setTraceNodes(activeConversationId, items));
    void commands.getTaskList(activeConversationId).then((taskList) => setTaskList(activeConversationId, taskList ?? undefined));
  }, [
    activeConversationId,
    hasLoadedActiveMessages,
    setMessages,
    setOptionConfirmations,
    setTraceNodes,
    setDocumentActivities,
    setRuns,
    setSubagentRuns,
    setTaskList,
    setToolCalls,
  ]);

  const updateConversation = useMutation({
    mutationFn: (payload: Partial<Conversation> & { id: string }) => commands.updateConversation(payload),
    onSuccess: (conversation) => upsertConversation(conversation),
  });

  const selectedDraftAgent = useMemo(
    () => agents.find((agent) => agent.id === activeDraftAgentId && agent.enabled) ?? resolveMentionedAgent(draft, agents),
    [activeDraftAgentId, agents, draft],
  );
  const agentMentionOptions = useMemo(() => filterAgentMentionOptions(draft, agents), [agents, draft]);
  const visibleAgentMentionOptions = agentMentionMenuOpen ? agentMentionOptions : [];
  useEffect(() => {
    setAgentMentionIndex(0);
  }, [draft]);
  useEffect(() => {
    const handlePointerDown = (event: PointerEvent) => {
      if (!agentMentionContainerRef.current?.contains(event.target as Node)) {
        setAgentMentionMenuOpen(false);
      }
    };
    document.addEventListener("pointerdown", handlePointerDown);
    return () => document.removeEventListener("pointerdown", handlePointerDown);
  }, []);
  const handleSelectDraftAgent = (agent: AgentDefinition) => {
    setDraft((value) => removeActiveAgentMention(applyAgentMention(value, agent), agent));
    setActiveDraftAgentId(agent.id);
    setAgentMentionIndex(0);
    setAgentMentionMenuOpen(false);
    inputRef.current?.focus();
  };
  const handleClearDraftAgent = () => {
    if (!selectedDraftAgent) return;
    setDraft((value) => removeActiveAgentMention(value, selectedDraftAgent));
    setActiveDraftAgentId(undefined);
  };
  const openDocumentLibrary = (focus?: Omit<DocumentLibraryFocus, "focusKey">) => {
    setMainView("documents");
    setIsComposingNewChat(false);
    setDocumentPreview(undefined);
    setDocumentLibraryFocus({ ...focus, focusKey: Date.now() });
  };
  const applyConversationSnapshot = (snapshot: ConversationSnapshot, activate = false) => {
    upsertConversation(snapshot.conversation);
    setMessages(snapshot.conversation.id, snapshot.messages);
    setRuns(snapshot.conversation.id, snapshot.runs);
    setToolCalls(snapshot.conversation.id, snapshot.toolCalls);
    setTaskList(snapshot.conversation.id, snapshot.taskList);
    setSubagentRuns(snapshot.conversation.id, snapshot.subagentRuns);
    setTraceNodes(snapshot.conversation.id, snapshot.traceNodes ?? []);
    void commands.listDocumentActivities(snapshot.conversation.id).then((items) =>
      setDocumentActivities(snapshot.conversation.id, items),
    );
    void commands.listTraceNodes(snapshot.conversation.id).then((items) => setTraceNodes(snapshot.conversation.id, items));
    if (activate) {
      setActiveConversation(snapshot.conversation.id);
      setIsComposingNewChat(false);
    }
  };
  const refreshConversationSnapshot = async (conversationId: string) => {
    const [messages, runs, toolCalls, taskList, subagentRuns, documentActivities, optionConfirmations, traceNodes] = await Promise.all([
      commands.listMessages(conversationId),
      commands.listRuns(conversationId),
      commands.listToolCalls(conversationId),
      commands.getTaskList(conversationId),
      commands.listSubagentRuns(conversationId),
      commands.listDocumentActivities(conversationId),
      commands.listOptionConfirmations(conversationId),
      commands.listTraceNodes(conversationId),
    ]);
    setMessages(conversationId, messages);
    setRuns(conversationId, runs);
    setToolCalls(conversationId, toolCalls);
    setTaskList(conversationId, taskList ?? undefined);
    setSubagentRuns(conversationId, subagentRuns);
    setDocumentActivities(conversationId, documentActivities);
    setOptionConfirmations(conversationId, optionConfirmations);
    setTraceNodes(conversationId, traceNodes);
  };
  const handleRetryMessage = async (message: Message) => {
    const result = await commands.retryMessage(message.conversationId, message.id);
    upsertRun(result.run);
    upsertMessages([result.userMessage, result.assistantMessage]);
    await refreshConversationSnapshot(message.conversationId);
    setForceScrollKey((value) => value + 1);
  };
  const handleRollbackMessage = async (message: Message) => {
    const snapshot = await commands.rollbackConversation(message.conversationId, message.id);
    applyConversationSnapshot(snapshot);
    if (message.role === "user") {
      setDraft(message.content, snapshot.conversation.id);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  };
  const handleBranchMessage = async (message: Message) => {
    const snapshot = await commands.branchConversation(message.conversationId, message.id);
    applyConversationSnapshot(snapshot, true);
    if (message.role === "user") {
      setDraft(message.content, snapshot.conversation.id);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  };

  const startChat = useMutation({
    mutationFn: async (content: string) => {
      let conversationId = activeConversation?.id;
      if (!conversationId) {
        const draftProvider = providers.find((item) => item.id === selectedModelOption?.providerId);
        const conversation = await commands.createConversation({
          title: "新会话",
          providerId: draftProvider?.id,
          modelId: selectedModelId,
        });
        upsertConversation(conversation);
        setActiveConversation(conversation.id);
        setMessages(conversation.id, []);
        setIsComposingNewChat(false);
        conversationId = conversation.id;
      } else if (activeConversation?.quickPanelMcpEnabled) {
        const conversation = await commands.updateConversation({
          id: conversationId,
          quickPanelMcpEnabled: false,
        });
        upsertConversation(conversation);
      }
      return commands.startRun({
        conversationId,
        content: stripFirstAgentMention(content, agents),
        agentId: selectedDraftAgent?.id,
      });
    },
    onSuccess: ({ run, userMessage, assistantMessage }) => {
      upsertRun(run);
      upsertMessages([userMessage, assistantMessage]);
      clearConversationDraft(userMessage.conversationId);
      clearConversationDraft(NEW_CHAT_DRAFT_ID);
      clearConversationDraftModel(NEW_CHAT_DRAFT_ID);
      setActiveDraftAgentId(undefined);
      setForceScrollKey((value) => value + 1);
    },
  });

  const handleStopChat = (runId: string) => {
    requestRunCancellation(runId);
    void commands.cancelRun(runId).catch(() => resolveRunCancellation(runId));
  };

  const enabledProviders = useMemo(() => providers.filter((item) => item.enabled), [providers]);
  const standardConversations = useMemo(
    () => conversations.filter((conversation) => conversation.quickPanelMcpEnabled === undefined),
    [conversations],
  );
  const quickConversations = useMemo(
    () => sortQuickConversations(conversations.filter((conversation) => conversation.quickPanelMcpEnabled !== undefined)),
    [conversations],
  );

  const modelOptions = useMemo(
    () =>
      enabledProviders.flatMap((provider) =>
        (provider.modelIds?.length ? provider.modelIds : [provider.defaultModel])
          .filter((model) => providerModelConfig(provider, model).enabled)
          .map((model) => ({ label: model, value: `${provider.id}:${model}`, model, providerId: provider.id, group: provider.label })),
      ),
    [enabledProviders],
  );
  const systemConfigQuery = useQuery({
    queryKey: ["system-config"],
    queryFn: () => commands.getSystemConfig(),
  });
  const chatAiDisabledReason =
    draft.trim().length === 0 ? "草稿为空。" : aiAssistAvailability(systemConfigQuery.data, providers);
  const optimizeDraft = async () => {
    if (chatAiDisabledReason || chatAiLoading) return;
    setChatAiLoading(true);
    try {
      const result = await commands.aiAssistGenerate({ kind: "chatRewrite", input: draft });
      setChatAiPreview({
        title: "输入优化预览",
        text: result.text,
        onReplace: () => {
          setDraft(result.text);
          setChatAiPreview(undefined);
        },
        onAppend: () => {
          setDraft((value) => [value, result.text].filter(Boolean).join("\n\n"));
          setChatAiPreview(undefined);
        },
      });
    } finally {
      setChatAiLoading(false);
    }
  };
  const defaultModelValue = modelOptions[0]?.value ?? "";
  const newChatModelValue = useAppStore((state) => state.draftModelByConversationId[NEW_CHAT_DRAFT_ID] ?? "");
  const activeModelValue = activeConversation
    ? `${activeConversation.providerId}:${activeConversation.modelId}`
    : undefined;
  const selectedModelOption =
    modelOptions.find((option) => option.value === (activeModelValue ?? newChatModelValue)) ??
    modelOptions[0];
  const selectedModelId =
    selectedModelOption?.model ?? "";
  const selectedModelValue = selectedModelOption?.value ?? "";
  const currentRunId = activeConversation?.id ? activeRunIdByConversationId[activeConversation.id] : undefined;
  const currentRun = currentRunId ? runsById[currentRunId] : undefined;
  const isCurrentStreaming = currentRun?.status === "running" || currentRun?.status === "waitingApproval";
  const isCurrentStopping = currentRunId ? !!pendingCancellationByRunId[currentRunId] : false;
  const canSend = stripFirstAgentMention(draft, agents).trim().length > 0 && !isCurrentStreaming && selectedModelId.length > 0;
  const handleModelChange = (value: string) => {
    const option = modelOptions.find((item) => item.value === value);
    if (!option) return;
    const modelId = option.model;
    const nextProvider = providers.find((item) => item.id === option.providerId);
    if (!nextProvider) return;
    if (activeConversation) {
      updateConversation.mutate({
        id: activeConversation.id,
        modelId,
        providerId: nextProvider.id,
      });
    } else {
      setConversationDraftModel(NEW_CHAT_DRAFT_ID, value);
    }
  };
  useEffect(() => {
    if (activeConversation || newChatModelValue || !defaultModelValue) return;
    setConversationDraftModel(NEW_CHAT_DRAFT_ID, defaultModelValue);
  }, [activeConversation, defaultModelValue, newChatModelValue, setConversationDraftModel]);
  const headerTitle = isComposingNewChat ? "新对话" : activeConversation?.title ?? "暂无会话";
  const pageTitle = isDocumentLibraryView ? "文档库" : headerTitle;

  const handleSelectConversation = (conversationId: string) => {
    setMainView("chat");
    setIsComposingNewChat(false);
    setActiveConversation(conversationId);
  };

  const handleStartRenameConversation = (event: MouseEvent<HTMLButtonElement>, conversation: Conversation) => {
    event.stopPropagation();
    setRenamingConversationId(conversation.id);
    setRenameDraft(conversation.title);
  };

  const handleCancelRenameConversation = () => {
    setRenamingConversationId(undefined);
    setRenameDraft("");
  };

  const handleCommitRenameConversation = (conversation: Conversation) => {
    const title = renameDraft.trim();
    handleCancelRenameConversation();
    if (!title || title === conversation.title) return;
    updateConversation.mutate({ id: conversation.id, title });
  };

  const renderConversationItems = (items: Conversation[], sectionKey: string) =>
    items.map((conversation, index) => {
      const approvals = approvalsByConversationId[conversation.id] ?? [];
      const confirmations = optionConfirmationsByConversationId[conversation.id] ?? [];
      return (
        <div
          key={conversation.id}
          role="button"
          tabIndex={0}
          title={conversation.title}
          className={cn(
            "group relative mb-1 w-full cursor-pointer rounded-lg border border-transparent px-3 py-2 text-left transition animate-rise-in",
            mainView === "chat" && !isComposingNewChat && activeConversationId === conversation.id
              ? "border-accent/35 bg-accent/[0.14] shadow-sm dark:bg-accent/[0.24]"
              : "hover:bg-muted",
          )}
          style={{ animationDelay: `${index * 34}ms` }}
          onClick={() => handleSelectConversation(conversation.id)}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              handleSelectConversation(conversation.id);
            }
          }}
        >
          <div className="flex min-h-5 items-center justify-between gap-2">
            <div className="min-w-0 flex-1 truncate pl-1 text-sm font-medium leading-5">
              <AnimatedTitle value={conversation.title} />
            </div>
            {(approvals.length > 0 || confirmations.length > 0) && (
              <button
                type="button"
                className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] font-medium text-accent"
                onClick={(event) => {
                  event.stopPropagation();
                  handleSelectConversation(conversation.id);
                }}
              >
                待确认
              </button>
            )}
            <div className="relative ml-auto flex h-5 w-10 shrink-0 items-center justify-end text-xs text-muted-foreground">
              <span className="transition group-hover:opacity-0">{formatTime(conversation.createdAt)}</span>
              <div className="absolute right-0 flex items-center gap-1 opacity-0 transition group-hover:opacity-80">
                <button
                  type="button"
                  className="flex h-5 w-5 items-center justify-center transition hover:text-foreground"
                  onClick={(event) => handleStartRenameConversation(event, conversation)}
                  aria-label={`重命名${sectionKey === "quick" ? "快捷" : ""}会话`}
                  title="重命名"
                >
                  <Pencil className="size-3.5" />
                </button>
                <button
                  type="button"
                  className="flex h-5 w-5 items-center justify-center transition hover:text-destructive"
                  onClick={(event) => {
                    event.stopPropagation();
                    void commands.deleteConversation(conversation.id).then(() => removeConversation(conversation.id));
                  }}
                  aria-label={`删除${sectionKey === "quick" ? "快捷" : ""}会话`}
                  title="删除"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>
      );
    });

  const renamingConversation = renamingConversationId
    ? conversations.find((conversation) => conversation.id === renamingConversationId)
    : undefined;
  const canSaveRename = !!renamingConversation && renameDraft.trim().length > 0;

  return (
    <main className="h-screen overflow-hidden text-foreground">
      <div className="grid h-full grid-cols-[280px_minmax(0,1fr)] overflow-hidden bg-[radial-gradient(circle_at_top_left,hsl(var(--accent)/0.13),transparent_34rem),linear-gradient(135deg,hsl(var(--background)),hsl(var(--panel)))] max-md:grid-cols-1">
        <aside className="flex min-h-0 flex-col border-r bg-panel/70 max-md:hidden">
          <div className="h-12 shrink-0" onMouseDown={beginWindowDrag} />
          <div className="flex-1 overflow-y-auto p-2 pt-0">
            <div className="mb-4 space-y-1">
              <button
                className={cn(
                  "group w-full rounded-lg border border-transparent px-3 py-2 text-left transition",
                  mainView === "chat" && isComposingNewChat
                    ? "border-accent/35 bg-accent/[0.14] shadow-sm dark:bg-accent/[0.24]"
                    : "hover:bg-muted",
                )}
                onClick={() => {
                  setMainView("chat");
                  setIsComposingNewChat(true);
                }}
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2 truncate text-sm font-medium">
                    <MessageSquarePlus className="size-4" />
                    新对话
                  </div>
                </div>
              </button>
              <button
                className={cn(
                  "group w-full rounded-lg border border-transparent px-3 py-2 text-left transition",
                  mainView === "documents"
                    ? "border-accent/35 bg-accent/[0.14] shadow-sm dark:bg-accent/[0.24]"
                    : "hover:bg-muted",
                )}
                onClick={() => {
                  openDocumentLibrary();
                }}
              >
                <div className="flex items-center justify-between gap-3">
                  <div className="flex min-w-0 items-center gap-2 truncate text-sm font-medium">
                    <FileText className="size-4" />
                    文档库
                  </div>
                </div>
              </button>
            </div>
            <div className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
              会话
            </div>
            {standardConversations.length > 0 ? (
              renderConversationItems(standardConversations, "regular")
            ) : (
              <div className="rounded-lg px-3 py-2 text-sm text-muted-foreground">暂无会话</div>
            )}
            <div className="mb-2 mt-3 px-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
              快捷会话
            </div>
            {quickConversations.length > 0 ? (
              renderConversationItems(quickConversations, "quick")
            ) : (
              <div className="rounded-lg px-3 py-2 text-sm text-muted-foreground">暂无快捷会话</div>
            )}
          </div>
          <div className="border-t p-3">
            <div className="flex items-center gap-2">
              <Button className="min-w-0 flex-1 justify-start" variant="ghost" onClick={() => setSettingsOpen(true)}>
                <Settings2 className="size-4" />
                设置
              </Button>
              <Button
                className="size-8 shrink-0 rounded-xl"
                size="icon"
                variant="ghost"
                onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
                aria-label="切换主题"
              >
                {theme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
              </Button>
            </div>
          </div>
        </aside>

        <div className="flex min-h-0 min-w-0 flex-1 overflow-hidden">
        <section className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
          <header className="flex h-12 items-center justify-between border-b bg-transparent px-5">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <Sparkles className="size-4 text-accent" />
                <h1 className="min-w-0 truncate text-base font-semibold">
                  <AnimatedTitle value={pageTitle} />
                </h1>
                {!isComposingNewChat && !isDocumentLibraryView && (
                  <LlmUsageIndicator conversation={activeConversation} messages={activeMessages} providers={providers} />
                )}
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Button
                className="hidden max-md:inline-flex"
                size="sm"
                onClick={() => {
                  setMainView("chat");
                  setIsComposingNewChat(true);
                }}
              >
                <Plus className="size-4" />
                新建
              </Button>
              <Button className="size-8 rounded-xl md:hidden" size="icon" variant="ghost" onClick={() => setSettingsOpen(true)}>
                <Settings2 className="size-4" />
              </Button>
            </div>
          </header>

          {isDocumentLibraryView ? (
            <div className="min-h-0 flex-1 overflow-y-auto p-4">
              <DocumentLibrarySettings embedded focus={documentLibraryFocus} />
            </div>
          ) : (
          <>
            <div className="relative min-h-0 flex-1">
              <ChatViewport
                className="h-full"
                conversationId={activeConversation?.id}
                itemIds={activeMessageIds}
                empty={<EmptyState onStart={(value) => setDraft(value)} />}
                forceScrollKey={forceScrollKey}
                renderItem={(messageId) => (
                  <MainMessageBlock
                    key={messageId}
                    messageId={messageId}
                    messageIds={activeMessageIds}
                    taskListAnchorId={activeTaskListAnchorId}
                    optionConfirmations={activeOptionConfirmations}
                    actionsDisabled={isCurrentStreaming}
                    onRetry={handleRetryMessage}
                    onRollback={handleRollbackMessage}
                    onBranch={handleBranchMessage}
                    onOpenDocumentPreview={setDocumentPreview}
                  />
                )}
              />
              <DocumentPreviewDialog preview={documentPreview} onOpenChange={(open) => !open && setDocumentPreview(undefined)} />
            </div>

            <div className="shrink-0 border-t bg-transparent p-4">
            <div className="min-w-0 w-full">
              <div ref={agentMentionContainerRef} className="relative rounded-xl border bg-panel-strong/90 p-2 shadow-sm transition focus-within:shadow-glow">
                {activeApproval ? (
                  <ToolApprovalConfirmationBar
                    approval={activeApproval}
                    onRespond={(approved) => commands.respondMcpToolApproval(activeApproval.approvalId, approved)}
                  />
                ) : activeOptionConfirmation ? (
                  <OptionConfirmationBar
                    confirmation={activeOptionConfirmation}
                    onRespond={(payload) => commands.respondOptionConfirmation(payload)}
                  />
                ) : (
                  <>
                    <AgentMentionMenu
                      agents={visibleAgentMentionOptions}
                      activeIndex={agentMentionIndex}
                      onSelect={handleSelectDraftAgent}
                    />
                    <textarea
                      ref={inputRef}
                      value={draft}
                      onFocus={() => setAgentMentionMenuOpen(getAgentMentionQuery(draft) !== undefined)}
                      onChange={(event) => {
                        setDraft(event.target.value);
                        setAgentMentionMenuOpen(getAgentMentionQuery(event.target.value) !== undefined);
                      }}
                      onKeyDown={(event) => {
                        if (visibleAgentMentionOptions.length > 0) {
                          if (event.key === "ArrowDown") {
                            event.preventDefault();
                            setAgentMentionIndex((index) => (index + 1) % visibleAgentMentionOptions.length);
                            return;
                          }
                          if (event.key === "ArrowUp") {
                            event.preventDefault();
                            setAgentMentionIndex((index) => (index - 1 + visibleAgentMentionOptions.length) % visibleAgentMentionOptions.length);
                            return;
                          }
                          if (event.key === "Enter" || event.key === "Tab") {
                            event.preventDefault();
                            handleSelectDraftAgent(visibleAgentMentionOptions[agentMentionIndex] ?? visibleAgentMentionOptions[0]);
                            return;
                          }
                          if (event.key === "Escape") {
                            event.preventDefault();
                            setAgentMentionMenuOpen(false);
                            setDraft((value) => value.replace(/(^|\s)@([^\s@]*)$/u, "$1"));
                            return;
                          }
                        }
                        if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && canSend) {
                          event.preventDefault();
                          startChat.mutate(draft.trim());
                        }
                      }}
                      rows={3}
                      placeholder="输入问题、计划、重构或模型对比..."
                      className="max-h-40 w-full resize-none bg-transparent px-2 py-2 text-sm outline-none placeholder:text-muted-foreground"
                    />
                    <div className="flex min-w-0 items-center justify-between gap-3 px-1 pb-1" onMouseDown={(event) => event.preventDefault()}>
                      <div className="min-w-0">
                        {selectedDraftAgent && (
                          <span className="inline-flex h-8 max-w-[260px] items-center gap-1.5 rounded-full border border-accent/35 bg-accent/10 pl-3 pr-1.5 text-[11px] font-medium text-accent">
                            <span className="truncate">@{selectedDraftAgent.name}</span>
                            <button
                              type="button"
                              className="grid size-5 shrink-0 place-items-center rounded-full text-accent/70 transition hover:bg-accent/15 hover:text-accent"
                              onClick={handleClearDraftAgent}
                              onMouseDown={(event) => event.preventDefault()}
                              aria-label="清除当前智能体"
                              title="清除当前智能体"
                            >
                              <X className="size-3" />
                            </button>
                          </span>
                        )}
                      </div>
                      <div className="flex min-w-0 shrink-0 items-center gap-2">
                        <Select
                          className="h-8 w-[260px] max-w-[42vw] bg-background/70 text-xs"
                          value={selectedModelValue}
                          onValueChange={handleModelChange}
                          options={modelOptions.map((option) => ({
                            label: option.label,
                            value: option.value,
                            group: option.group,
                          }))}
                        />
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={!!chatAiDisabledReason || chatAiLoading}
                          title={chatAiDisabledReason}
                          onClick={() => void optimizeDraft()}
                        >
                          <Sparkles className="size-4" />
                          {chatAiLoading ? "优化中" : "优化"}
                        </Button>
                        {isCurrentStreaming && currentRunId ? (
                          <Button
                            size="sm"
                            variant="danger"
                            disabled={isCurrentStopping}
                            onClick={() => handleStopChat(currentRunId)}
                          >
                            <CircleStop className="size-4" />
                            {isCurrentStopping ? "正在停止..." : "停止"}
                          </Button>
                        ) : (
                          <Button size="sm" variant="primary" disabled={!canSend} onClick={() => startChat.mutate(draft.trim())}>
                            <Send className="size-4" />
                            发送
                          </Button>
                        )}
                      </div>
                    </div>
                  </>
                )}
              </div>
              <AiPreviewDialog preview={chatAiPreview} onOpenChange={(open) => !open && setChatAiPreview(undefined)} />
            </div>
          </div>
          </>
          )}
        </section>
        {!isDocumentLibraryView && (
        <div className="hidden min-w-0 shrink-0 lg:flex">
          <aside
            className={cn(
              "overflow-hidden border-l bg-transparent transition-[width,opacity] duration-200",
              taskListSidebarOpen ? "w-[280px] opacity-100" : "w-0 opacity-0",
            )}
          >
            <div className="flex h-full w-[280px] min-w-0 flex-col">
              <div className="flex h-12 items-center border-b px-4">
                <div className="text-sm font-semibold">
                  {rightPanelView === "tasks" ? "任务清单" : rightPanelView === "subagents" ? "子智能体" : "文档"}
                </div>
              </div>
              <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
                {rightPanelView === "tasks" ? (
                  activeTaskList ? (
                    <TaskListPanel taskList={activeTaskList} />
                  ) : (
                    <div className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm text-muted-foreground">
                      当前会话还没有任务清单。
                    </div>
                  )
                ) : rightPanelView === "subagents" ? (
                  <SubagentPanel runs={activeSubagentRuns} />
                ) : (
                  <ActiveDocumentPanel
                    activities={activeDocumentActivities}
                    onOpenDocumentPreview={setDocumentPreview}
                    onOpenDocumentLibrary={openDocumentLibrary}
                  />
                )}
              </div>
            </div>
          </aside>
          <aside className="flex w-14 shrink-0 flex-col items-center border-l bg-transparent py-3">
            <button
              type="button"
              className={cn(
                "relative flex size-8 items-center justify-center rounded-xl border transition",
                taskListSidebarOpen && rightPanelView === "tasks"
                  ? "border-accent/30 bg-accent/12 text-accent shadow-sm"
                  : "border-transparent text-muted-foreground hover:bg-muted/60 hover:text-foreground",
              )}
              onClick={() => {
                setRightPanelView("tasks");
                setTaskListSidebarOpen((value) => (rightPanelView === "tasks" ? !value : true));
              }}
              aria-label={taskListSidebarOpen ? "折叠任务清单" : "展开任务清单"}
              title={taskListSidebarOpen ? "折叠任务清单" : "展开任务清单"}
            >
              <ListTodo className="size-4" />
              {activeTaskList && (
                <span className="absolute right-1 top-1 size-1.5 rounded-full bg-accent" />
              )}
            </button>
            <button
              type="button"
              className={cn(
                "relative mt-2 flex size-8 items-center justify-center rounded-xl border transition",
                taskListSidebarOpen && rightPanelView === "subagents"
                  ? "border-accent/30 bg-accent/12 text-accent shadow-sm"
                  : "border-transparent text-muted-foreground hover:bg-muted/60 hover:text-foreground",
              )}
              onClick={() => {
                setRightPanelView("subagents");
                setTaskListSidebarOpen((value) => (rightPanelView === "subagents" ? !value : true));
              }}
              aria-label={taskListSidebarOpen ? "折叠子智能体" : "展开子智能体"}
              title={taskListSidebarOpen ? "折叠子智能体" : "展开子智能体"}
            >
              <Bot className="size-4" />
              {activeSubagentRuns.some((run) => run.status === "queued" || run.status === "running") && (
                <span className="absolute right-1 top-1 size-1.5 rounded-full bg-accent" />
              )}
            </button>
            <button
              type="button"
              className={cn(
                "relative mt-2 flex size-8 items-center justify-center rounded-xl border transition",
                taskListSidebarOpen && rightPanelView === "documents"
                  ? "border-accent/30 bg-accent/12 text-accent shadow-sm"
                  : "border-transparent text-muted-foreground hover:bg-muted/60 hover:text-foreground",
              )}
              onClick={() => {
                setRightPanelView("documents");
                setTaskListSidebarOpen((value) => (rightPanelView === "documents" ? !value : true));
              }}
              aria-label={taskListSidebarOpen ? "折叠文档面板" : "展开文档面板"}
              title={taskListSidebarOpen ? "折叠文档面板" : "展开文档面板"}
            >
              <FileText className="size-4" />
              {activeDocumentActivities.length > 0 && (
                <span className="absolute right-1 top-1 size-1.5 rounded-full bg-accent" />
              )}
            </button>
          </aside>
        </div>
        )}
        </div>

      </div>
      <SettingsDialog
        open={settingsOpen}
        onOpenChange={(open) => {
          if (!open && systemConfigDirty) {
            setPendingSettingsClose(true);
            return;
          }
          setSettingsOpen(open);
        }}
      >
        <Inspector
          providers={providers}
          agents={agents}
          servers={mcpServers}
          traceNodesByConversationId={traceNodesByConversationId}
          onProviderSaved={(provider) => {
            upsertProvider(provider);
          }}
          onAgentSaved={(agent) => upsertAgent(agent)}
          onAgentDeleted={(agentId) => removeAgent(agentId)}
          onMcpServerSaved={(server) => upsertMcpServer(server)}
          onMcpServerDeleted={(serverId) => removeMcpServer(serverId)}
          onSystemConfigDirtyChange={setSystemConfigDirty}
        />
      </SettingsDialog>
      <UnsavedChangesDialog
        open={pendingSettingsClose}
        onCancel={() => setPendingSettingsClose(false)}
        onDiscard={() => {
          setPendingSettingsClose(false);
          setSystemConfigDirty(false);
          setSettingsOpen(false);
        }}
      />
      <Dialog.Root
        open={!!renamingConversation}
        onOpenChange={(open) => {
          if (!open) handleCancelRenameConversation();
        }}
      >
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-[61] w-[min(420px,calc(100vw-40px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
            <Dialog.Title className="text-base font-semibold">重命名会话</Dialog.Title>
            <Dialog.Description className="mt-1 text-sm leading-5 text-muted-foreground">
              输入一个新的会话标题。
            </Dialog.Description>
            <form
              className="mt-4 space-y-4"
              onSubmit={(event) => {
                event.preventDefault();
                if (renamingConversation && canSaveRename) {
                  handleCommitRenameConversation(renamingConversation);
                }
              }}
            >
              <input
                autoFocus
                className="h-10 w-full rounded-lg border bg-background/70 px-3 text-sm outline-none transition focus:border-accent/40 focus:ring-2 focus:ring-accent/25"
                value={renameDraft}
                onChange={(event) => setRenameDraft(event.target.value)}
                placeholder="会话标题"
              />
              <div className="flex justify-end gap-2">
                <Dialog.Close asChild>
                  <Button type="button" variant="ghost">
                    取消
                  </Button>
                </Dialog.Close>
                <Button type="submit" variant="primary" disabled={!canSaveRename}>
                  保存
                </Button>
              </div>
            </form>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </main>
  );
}

function EmptyState({ onStart }: { onStart: (value: string) => void }) {
  return (
    <div className="grid min-h-[55vh] place-items-center text-center animate-rise-in">
      <div>
        <div className="mx-auto mb-5 grid size-14 place-items-center rounded-xl bg-accent text-accent-foreground shadow-glow">
          <BrainCircuit className="size-7" />
        </div>
        <h2 className="font-display text-4xl font-semibold tracking-tight">把复杂工作安静地理清。</h2>
        <p className="mx-auto mt-3 max-w-xl text-sm leading-6 text-muted-foreground">
          从一句提示开始，为每个会话绑定模型供应商，并把常用参数留在触手可及的位置。
        </p>
        <div className="mt-6 flex justify-center gap-2">
          {["总结我的当前计划", "对比 GPT、Claude、Gemini", "规划一个 MCP 服务器"].map((item) => (
            <Button key={item} variant="quiet" size="sm" onClick={() => onStart(item)}>
              {item}
            </Button>
          ))}
        </div>
      </div>
    </div>
  );
}

const MainMessageBlock = memo(function MainMessageBlock({
  messageId,
  messageIds,
  taskListAnchorId,
  optionConfirmations,
  actionsDisabled,
  onRetry,
  onRollback,
  onBranch,
  onOpenDocumentPreview,
}: {
  messageId: string;
  messageIds: string[];
  taskListAnchorId?: string;
  optionConfirmations: OptionConfirmationEvent[];
  actionsDisabled?: boolean;
  onRetry: (message: Message) => void | Promise<void>;
  onRollback: (message: Message) => void | Promise<void>;
  onBranch: (message: Message) => void | Promise<void>;
  onOpenDocumentPreview: (target: DocumentPreviewTarget) => void;
}) {
  const messageData = useAppStore(
    useShallow((state) => {
      const message = state.messagesById[messageId];
      if (!message) return undefined;
      return {
        message,
        messagesById: state.messagesById,
        runsById: state.runsById,
        toolCallsByRunId: state.toolCallsByRunId,
        subagentRuns: state.subagentRunsByConversationId[message.conversationId] ?? EMPTY_SUBAGENT_RUNS,
        documentActivities: state.documentActivitiesByConversationId[message.conversationId] ?? EMPTY_DOCUMENT_ACTIVITIES,
        taskList: withTaskItems(state.taskListByConversationId[message.conversationId]),
        optionResults: state.optionConfirmationResultsByMessageId[message.id] ?? EMPTY_OPTION_CONFIRMATIONS,
        subagentOptionResultsByRunId: state.optionConfirmationResultsByMessageId,
        traceNodes: state.traceNodesByConversationId[message.conversationId] ?? EMPTY_TRACE_NODES,
      };
    }),
  );
  const message = messageData?.message;
  const calls = useAppStore(
    useShallow((state) =>
      message?.runId
        ? (state.toolCallsByRunId[message.runId] ?? EMPTY_TOOL_CALLS).filter((toolCall) => toolCall.messageId === message.id)
        : EMPTY_TOOL_CALLS,
    ),
  );
  const taskList = useAppStore((state) =>
    taskListAnchorId === messageId && message
      ? withTaskItems(state.taskListByConversationId[message.conversationId])
      : undefined,
  );
  const subagents = useAppStore(
    useShallow((state) =>
      message
        ? (state.subagentRunsByConversationId[message.conversationId] ?? EMPTY_SUBAGENT_RUNS).filter(
            (run) => run.messageId === message.id,
          )
        : EMPTY_SUBAGENT_RUNS,
    ),
  );
  const documentActivities = useAppStore(
    useShallow((state) =>
      message
        ? (state.documentActivitiesByConversationId[message.conversationId] ?? EMPTY_DOCUMENT_ACTIVITIES).filter(
            (activity) => activity.messageId === message.id,
          )
        : EMPTY_DOCUMENT_ACTIVITIES,
    ),
  );
  const mainDocumentActivities = documentActivities.filter((activity) => !activity.subagentRunId);

  if (!message || !messageData) return null;
  if (isContextCompactionMessage(message)) {
    return <ContextCompactionNotice message={message} />;
  }

  const hasCards = message.role === "assistant" && (
    calls.length > 0 ||
    subagents.length > 0 ||
    mainDocumentActivities.length > 0 ||
    Boolean(taskList)
  );
  const isAssistantTurnBoundary =
    message.role === "assistant" && (hasCards || Boolean(message.turnBoundary) || Boolean(message.toolIntro));
  const shouldHideToolIntro = message.role === "assistant" && Boolean(message.toolIntro) && message.status !== "error";
  const messageIndex = messageIds.indexOf(messageId);
  const nextMessage = messageIndex >= 0 ? messageData.messagesById[messageIds[messageIndex + 1]] : undefined;
  if (
    message.role === "assistant" &&
    !isAssistantTurnBoundary
    && nextMessage?.role === "assistant"
    && nextMessage.runId === message.runId
  ) {
    return null;
  }
  const mergedContent = mergeAdjacentAssistantContent(
    message,
    messageIndex,
    messageIds,
    messageData.messagesById,
    messageData.toolCallsByRunId,
    messageData.subagentRuns,
    messageData.documentActivities,
    taskListAnchorId,
    messageData.taskList,
  );
  const run = message.runId ? messageData.runsById[message.runId] : undefined;
  const mainOptionResults = messageData.optionResults.filter((result) => result.source !== "subagent");
  const canShowActions = canShowMessageActions(message, messageIndex, messageIds, messageData.messagesById, run?.status);
  const showThinkingIndicator = shouldShowThinkingIndicator(
    message,
    messageIndex,
    messageIds,
    messageData.messagesById,
    run?.status,
  );
  const waitingForUser = Boolean(message.runId && optionConfirmations.some((item) => item.runId === message.runId));
  const copyMessageTrace = async () => {
    const traceNodes = message.runId
      ? messageData.traceNodes.filter((node) => node.runId === message.runId)
      : messageData.traceNodes.filter((node) => node.messageId === message.id);
    await navigator.clipboard.writeText(JSON.stringify(traceNodes, null, 2));
  };

  return (
    <>
      {!shouldHideToolIntro && <MessageBubble message={message} content={mergedContent} />}
      {!shouldHideToolIntro && canShowActions && (
        <MessageActions
          message={message}
          content={mergedContent}
          actions={["copy", "trace", "retry", "rollback", "branch"]}
          disabled={actionsDisabled}
          onRetry={onRetry}
          onRollback={onRollback}
          onBranch={onBranch}
          onTrace={copyMessageTrace}
        />
      )}
      {message.role === "assistant" && calls.length > 0 && <ToolCallGroup calls={calls} className={MESSAGE_CARD_WIDTH_CLASS} />}
      {message.role === "assistant" && mainDocumentActivities.length > 0 && (
        <DocumentActivityGroup
          activities={mainDocumentActivities}
          className={MESSAGE_CARD_WIDTH_CLASS}
          onOpenDocumentPreview={onOpenDocumentPreview}
        />
      )}
      {message.role === "assistant" && mainOptionResults.length > 0 && (
        <OptionConfirmationResultGroup results={mainOptionResults} className={MESSAGE_CARD_WIDTH_CLASS} />
      )}
      {message.role === "assistant" && subagents.length > 0 && (
        <SubagentRunGroup
          runs={subagents}
          optionResultsByMessageId={messageData.subagentOptionResultsByRunId}
          documentActivities={documentActivities}
          onOpenDocumentPreview={onOpenDocumentPreview}
          className={MESSAGE_CARD_WIDTH_CLASS}
        />
      )}
      {taskList && <TaskListCard taskList={taskList} className={MESSAGE_CARD_WIDTH_CLASS} />}
      {showThinkingIndicator && <ThinkingIndicator waitingForUser={waitingForUser} />}
    </>
  );
});

function isContextCompactionMessage(message: Message) {
  return message.role === "internal" && message.content.startsWith("上下文已自动压缩。");
}

function ContextCompactionNotice({ message }: { message: Message }) {
  const [expanded, setExpanded] = useState(false);
  return (
    <div className={cn("flex", MESSAGE_CARD_WIDTH_CLASS)}>
      <div className="w-full rounded-lg border border-accent/20 bg-accent/5 px-3 py-2 text-xs text-muted-foreground shadow-sm">
        <button
          type="button"
          onClick={() => setExpanded((value) => !value)}
          className="flex w-full items-center justify-between gap-3 text-left"
        >
          <span className="inline-flex items-center gap-2 font-medium text-foreground">
            <Activity className="size-3.5 text-accent" />
            模型已压缩上下文
          </span>
          <span className="inline-flex items-center gap-1 text-[11px] text-muted-foreground">
            {expanded ? "收起摘要" : "查看摘要"}
            {expanded ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
          </span>
        </button>
        {expanded && (
          <div className="mt-2 max-h-72 overflow-auto rounded-md border border-border/45 bg-background/55 p-3 leading-5">
            <div className="whitespace-pre-wrap break-words">{message.content}</div>
          </div>
        )}
      </div>
    </div>
  );
}

function assistantMessageHasCards(
  message: Message,
  toolCallsByRunId: Record<string, ToolCall[]>,
  subagentRuns: SubagentRun[],
  documentActivities: DocumentActivity[],
  taskListAnchorId: string | undefined,
  taskList: TaskList | undefined,
) {
  if (message.role !== "assistant") return false;
  const calls = message.runId ? (toolCallsByRunId[message.runId] ?? []).filter((toolCall) => toolCall.messageId === message.id) : [];
  const subagents = subagentRuns.filter((run) => run.messageId === message.id);
  const activities = documentActivities.filter((activity) => activity.messageId === message.id);
  return (
    calls.length > 0 ||
    subagents.length > 0 ||
    activities.length > 0 ||
    (taskListAnchorId === message.id && Boolean(taskList)) ||
    Boolean(message.turnBoundary) ||
    Boolean(message.toolIntro)
  );
}

function mergeAdjacentAssistantContent(
  message: Message,
  messageIndex: number,
  messageIds: string[],
  messagesById: Record<string, Message>,
  toolCallsByRunId: Record<string, ToolCall[]>,
  subagentRuns: SubagentRun[],
  documentActivities: DocumentActivity[],
  taskListAnchorId: string | undefined,
  taskList: TaskList | undefined,
) {
  if (message.role !== "assistant") return undefined;
  const parts: string[] = [];
  for (let index = messageIndex - 1; index >= 0; index -= 1) {
    const previous = messagesById[messageIds[index]];
    if (!previous || previous.role !== "assistant" || previous.runId !== message.runId) break;
    if (assistantMessageHasCards(previous, toolCallsByRunId, subagentRuns, documentActivities, taskListAnchorId, taskList)) break;
    if (previous.toolIntro) break;
    parts.unshift(previous.content);
  }
  if (parts.length === 0) return undefined;
  parts.push(message.content);
  const normalizedParts = parts.map((part) => part.trim()).filter(Boolean);
  return normalizedParts.length > 0 ? normalizedParts.join("\n\n") : undefined;
}

function canShowMessageActions(
  message: Message,
  messageIndex: number,
  messageIds: string[],
  messagesById: Record<string, Message>,
  runStatus?: string,
) {
  if (message.role === "system" || message.role === "internal") return false;
  if (message.role !== "assistant") return true;
  if (!message.runId) return true;
  if (runStatus === "running" || runStatus === "waitingApproval") return false;
  for (let index = messageIndex + 1; index < messageIds.length; index += 1) {
    const next = messagesById[messageIds[index]];
    if (!next || next.runId !== message.runId) continue;
    if (next.role === "assistant") return false;
  }
  return true;
}

function shouldShowThinkingIndicator(
  message: Message,
  messageIndex: number,
  messageIds: string[],
  messagesById: Record<string, Message>,
  runStatus?: string,
) {
  if (message.role !== "assistant" || !message.runId) return false;
  if (runStatus !== "running") return false;
  if (message.status !== "done" && !(message.status === "streaming" && message.content.trim().length > 0)) return false;
  for (let index = messageIndex + 1; index < messageIds.length; index += 1) {
    const next = messagesById[messageIds[index]];
    if (!next || next.runId !== message.runId) continue;
    if (next.role === "assistant") return false;
  }
  return true;
}

function ThinkingIndicator({ waitingForUser }: { waitingForUser: boolean }) {
  return (
    <div className={cn("flex", MESSAGE_CARD_WIDTH_CLASS)}>
      <div className="inline-flex items-center gap-2 rounded-full border border-border/40 bg-muted/20 px-3 py-1 text-[11px] text-muted-foreground/75 animate-rise-in">
        <span>{waitingForUser ? "等待用户操作" : "思考中"}</span>
        <span className="flex h-2 items-center gap-1 leading-none" aria-hidden="true">
          <span className="size-1 animate-caret rounded-full bg-muted-foreground/45 [animation-delay:-0.2s]" />
          <span className="size-1 animate-caret rounded-full bg-muted-foreground/45 [animation-delay:-0.1s]" />
          <span className="size-1 animate-caret rounded-full bg-muted-foreground/45" />
        </span>
      </div>
    </div>
  );
}

function OptionConfirmationResultGroup({
  results,
  className,
  compact = false,
}: {
  results: OptionConfirmationEvent[];
  className?: string;
  compact?: boolean;
}) {
  return (
    <div className={cn("space-y-1.5", className)}>
      {results.map((result) => {
        const answer = result.cancelled ? "已取消" : (result.customValue || result.label || "已确认");
        return (
          <div
            key={result.confirmationId}
            className={cn(
              "flex items-center gap-2 rounded-lg border border-accent/15 bg-accent/[0.06] text-xs text-muted-foreground",
              compact ? "px-2.5 py-1.5" : "px-3 py-2",
            )}
          >
            <CheckCircle2 className="size-3.5 shrink-0 text-accent/80" />
            <span className="shrink-0 text-muted-foreground/80">确认结果</span>
            {result.source === "subagent" && (
              <span className="rounded-full bg-muted/45 px-2 py-0.5 text-[11px]">
                {result.subagentName ?? "子智能体"}
              </span>
            )}
            <span className="min-w-0 truncate font-medium text-foreground/80">{answer}</span>
          </div>
        );
      })}
    </div>
  );
}

function documentActivityActionLabel(action: string) {
  switch (action) {
    case "list_collections":
      return "查看合集";
    case "search_documents":
      return "检索文档";
    case "read_document":
      return "读取文档";
    case "read_document_summary":
      return "读取摘要";
    case "create_collection":
      return "创建合集";
    case "create_document":
      return "创建文档";
    case "update_document":
      return "更新文档";
    case "patch_document":
      return "补丁更新";
    case "delete_document":
      return "删除文档";
    default:
      return action;
  }
}

function documentActivityPreviewTarget(activity: DocumentActivity): DocumentPreviewTarget | undefined {
  if (!activity.documentId && activity.action !== "delete_document") return undefined;
  return {
    documentId: activity.documentId,
    title: activity.documentTitle || activity.collectionName || "文档",
    collectionName: activity.collectionName,
    deleted: activity.action === "delete_document",
  };
}

function DocumentActivityGroup({
  activities,
  className,
  onOpenDocumentPreview,
  compact = false,
}: {
  activities: DocumentActivity[];
  className?: string;
  onOpenDocumentPreview: (target: DocumentPreviewTarget) => void;
  compact?: boolean;
}) {
  return (
    <div className={cn("space-y-1.5 animate-rise-in", className)}>
      {activities.map((activity) => {
        const target = documentActivityPreviewTarget(activity);
        const title = activity.documentTitle || activity.collectionName || "文档库";
        return (
          <div
            key={activity.id}
            className={cn(
              "flex items-center gap-2 rounded-lg border border-accent/15 bg-accent/[0.05] text-xs",
              compact ? "px-2.5 py-1.5" : "px-3 py-2",
            )}
          >
            <FileText className="size-3.5 shrink-0 text-accent" />
            <span className="shrink-0 text-muted-foreground">{documentActivityActionLabel(activity.action)}</span>
            {target ? (
              <button
                type="button"
                className="min-w-0 flex-1 truncate text-left font-medium text-foreground underline-offset-2 transition hover:text-accent hover:underline"
                onClick={() => onOpenDocumentPreview(target)}
              >
                {title}
              </button>
            ) : (
              <span className="min-w-0 flex-1 truncate font-medium">{title}</span>
            )}
            {activity.collectionName && activity.documentTitle && (
              <span className="hidden max-w-[160px] truncate text-[11px] text-muted-foreground sm:inline">
                {activity.collectionName}
              </span>
            )}
            {activity.detail && (
              <span className="hidden max-w-[220px] truncate text-[11px] text-muted-foreground lg:inline">
                {activity.detail}
              </span>
            )}
            <span
              className={cn(
                "shrink-0 rounded-full border px-2 py-0.5 text-[10px]",
                activity.status === "error"
                  ? "border-destructive/30 bg-destructive/10 text-destructive"
                  : "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300",
              )}
            >
              {activity.status === "error" ? "失败" : "完成"}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function ToolCallGroup({ calls, className }: { calls: ToolCall[]; className?: string }) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const toggle = (id: string) => setExpanded((prev) => ({ ...prev, [id]: !prev[id] }));
  return (
    <div className={cn("overflow-hidden rounded-xl border border-border/40 bg-muted/30 animate-rise-in", className)}>
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-border/30 bg-muted/50">
        <Wrench className="size-3.5 text-muted-foreground" />
        <span className="text-xs font-medium text-muted-foreground">工具调用</span>
        <span className="ml-auto text-[11px] text-muted-foreground/70">{calls.length}</span>
      </div>
      <div className="flex flex-col divide-y divide-border/20">
        {calls.map((activity) => {
          const summary = activity.result || activity.error || activity.status;
          const hasSummary = summary.trim().length > 0 && summary !== "running";
          const isOpen = expanded[activity.id];
          return (
            <div key={activity.id} className="px-3 py-2">
              <button
                type="button"
                onClick={hasSummary ? () => toggle(activity.id) : undefined}
                className={cn(
                  "flex w-full items-center gap-1.5 text-xs",
                  hasSummary && "cursor-pointer",
                )}
              >
                <span className="font-medium">{activity.serverName} / {activity.toolName}</span>
                {hasSummary && (
                  <ChevronDown className={cn("ml-auto size-3 shrink-0 text-muted-foreground transition-transform", isOpen && "rotate-180")} />
                )}
              </button>
              {isOpen && hasSummary && (
                <div className="mt-1.5 text-xs leading-5 text-muted-foreground whitespace-pre-wrap">
                  {summary}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function subagentStatusLabel(status: SubagentRun["status"]) {
  switch (status) {
    case "queued":
      return "排队";
    case "running":
      return "运行中";
    case "done":
      return "完成";
    case "error":
      return "失败";
    case "cancelled":
      return "已取消";
    default:
      return status;
  }
}

function subagentTone(status: SubagentRun["status"]) {
  switch (status) {
    case "running":
      return "border-accent/50 bg-accent/12 text-accent";
    case "done":
      return "border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300";
    case "error":
      return "border-destructive/35 bg-destructive/10 text-destructive";
    case "cancelled":
      return "border-muted-foreground/25 bg-muted/30 text-muted-foreground";
    default:
      return "border-border/60 bg-muted/40 text-muted-foreground";
  }
}

function inferSubagentType(run: SubagentRun) {
  switch (run.kind) {
    case "planner":
      return "规划";
    case "reviewer":
      return "评审";
    case "researcher":
      return "研究";
    case "worker":
      return "执行";
    case "agent":
      return "智能体";
    default:
      break;
  }
  const text = `${run.name} ${run.rolePrompt}`.toLowerCase();
  if (/(reviewer|review|critic|评审|审查|复核|审核)/.test(text)) return "评审";
  if (/(planner|planning|plan|规划|计划)/.test(text)) return "规划";
  if (/(researcher|research|调研|研究)/.test(text)) return "研究";
  if (/(worker|execute|implement|执行|实现)/.test(text)) return "执行";
  return "智能体";
}

function SubagentRunGroup({
  runs,
  optionResultsByMessageId,
  documentActivities,
  onOpenDocumentPreview,
  className,
}: {
  runs: SubagentRun[];
  optionResultsByMessageId: Record<string, OptionConfirmationEvent[]>;
  documentActivities: DocumentActivity[];
  onOpenDocumentPreview: (target: DocumentPreviewTarget) => void;
  className?: string;
}) {
  return (
    <div className={cn("space-y-2 animate-rise-in", className)}>
      {runs.map((run) => (
        <div key={run.id}>
          <SubagentRunCard run={run} allRuns={runs} />
          <SubagentRunAttachments
            optionResults={(optionResultsByMessageId[run.messageId] ?? EMPTY_OPTION_CONFIRMATIONS).filter(
              (result) => result.subagentRunId === run.id,
            )}
            documentActivities={documentActivities.filter((activity) => activity.subagentRunId === run.id)}
            onOpenDocumentPreview={onOpenDocumentPreview}
          />
        </div>
      ))}
    </div>
  );
}

function SubagentRunCard({
  run,
  allRuns = EMPTY_SUBAGENT_RUNS,
}: {
  run: SubagentRun;
  allRuns?: SubagentRun[];
}) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const isOpen = expanded[run.id] ?? false;
  const detail = run.result || run.error || run.task;
  const typeLabel = inferSubagentType(run);
  return (
    <div className="overflow-hidden rounded-lg border border-border/45 bg-panel/55 shadow-sm">
      <button
        type="button"
        onClick={() => setExpanded((prev) => ({ ...prev, [run.id]: !isOpen }))}
        className="flex w-full items-center gap-2.5 px-3 py-2 text-left transition hover:bg-muted/35"
      >
        <Bot className="size-3.5 shrink-0 text-accent" />
        <span className="shrink-0 rounded-full border border-border/50 bg-muted/30 px-2 py-0.5 text-[10px] leading-4 text-muted-foreground">
          {typeLabel}
        </span>
        <span className="min-w-0 flex-1 truncate text-[13px] font-semibold leading-5">{run.name}</span>
        <SubagentDependencyLabel run={run} allRuns={allRuns} />
        <span className={cn("shrink-0 rounded-full border px-2 py-0.5 text-[10px] leading-4", subagentTone(run.status))}>
          {subagentStatusLabel(run.status)}
        </span>
        <ChevronDown className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform", isOpen && "rotate-180")} />
      </button>
      {isOpen && (
        <div className="border-t border-border/30 px-3 py-2">
          <SubagentDetailScroll run={run} detail={detail} />
        </div>
      )}
    </div>
  );
}

function SubagentRunAttachments({
  optionResults,
  documentActivities,
  onOpenDocumentPreview,
}: {
  optionResults: OptionConfirmationEvent[];
  documentActivities: DocumentActivity[];
  onOpenDocumentPreview: (target: DocumentPreviewTarget) => void;
}) {
  if (optionResults.length === 0 && documentActivities.length === 0) return null;
  return (
    <div className="ml-5 mt-1.5 space-y-1.5 border-l border-border/50 pl-3">
      {documentActivities.length > 0 && (
        <DocumentActivityGroup
          activities={documentActivities}
          className="max-w-none"
          onOpenDocumentPreview={onOpenDocumentPreview}
          compact
        />
      )}
      {optionResults.length > 0 && <OptionConfirmationResultGroup results={optionResults} className="max-w-none" compact />}
    </div>
  );
}

function SubagentDependencyLabel({ run, allRuns }: { run: SubagentRun; allRuns: SubagentRun[] }) {
  if (run.dependsOn.length === 0) return null;
  const dependencyNames = run.dependsOn.map((id) => allRuns.find((item) => item.id === id)?.name ?? id);
  const label =
    dependencyNames.length === 1
      ? `依赖 ${dependencyNames[0]}`
      : `依赖 ${dependencyNames[0]} 等 ${dependencyNames.length} 个`;
  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <span className="max-w-[180px] shrink-0 truncate text-[10px] leading-4 text-muted-foreground/70">
            {label}
          </span>
        </Tooltip.Trigger>
        {dependencyNames.length > 1 && (
          <Tooltip.Portal>
            <Tooltip.Content
              side="top"
              sideOffset={6}
              className="z-[90] max-w-[280px] rounded-md border border-border/70 bg-panel-strong px-2 py-1 text-[11px] leading-5 text-foreground shadow-xl"
            >
              {dependencyNames.join("、")}
              <Tooltip.Arrow className="fill-panel-strong" />
            </Tooltip.Content>
          </Tooltip.Portal>
        )}
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

function SubagentDetailScroll({ run, detail }: { run: SubagentRun; detail: string }) {
  const preventScrollChaining = (event: React.WheelEvent<HTMLDivElement>) => {
    const target = event.currentTarget;
    const canScroll = target.scrollHeight > target.clientHeight;
    if (!canScroll) return;
    const atTop = target.scrollTop <= 0;
    const atBottom = target.scrollTop + target.clientHeight >= target.scrollHeight - 1;
    if ((event.deltaY < 0 && atTop) || (event.deltaY > 0 && atBottom)) {
      event.preventDefault();
      event.stopPropagation();
    }
  };
  return (
    <StickToBottom
      className="relative h-36 overflow-hidden rounded-lg border border-border/35 bg-background/25 overscroll-contain"
      initial="instant"
      resize="smooth"
    >
      <StickToBottom.Content
        scrollClassName="h-full overscroll-contain"
        className="space-y-2 px-3 py-2 text-xs leading-5 text-muted-foreground"
        onWheel={preventScrollChaining}
      >
        <div>
          <div className="mb-0.5 text-[10px] font-semibold uppercase text-muted-foreground/70">任务</div>
          <div className="whitespace-pre-wrap text-foreground/80">{run.task}</div>
        </div>
        {run.contextSummary && (
          <div>
            <div className="mb-0.5 text-[10px] font-semibold uppercase text-muted-foreground/70">上下文</div>
            <div className="whitespace-pre-wrap">{run.contextSummary}</div>
          </div>
        )}
        {detail && detail !== run.task && (
          <div>
            <div className="mb-0.5 text-[10px] font-semibold uppercase text-muted-foreground/70">
              {run.error ? "错误" : "结果"}
            </div>
            <div className="whitespace-pre-wrap">{detail}</div>
          </div>
        )}
        {run.dependsOn.length > 0 && (
          <div className="text-[11px] text-muted-foreground/70">依赖 {run.dependsOn.length} 个子智能体</div>
        )}
      </StickToBottom.Content>
    </StickToBottom>
  );
}

function getTaskListAnchorMessageId(
  messageIds: string[],
  messagesById: Record<string, Message>,
  taskList: TaskList,
) {
  if (taskList.messageId && messageIds.includes(taskList.messageId)) {
    return taskList.messageId;
  }
  for (let index = 0; index < messageIds.length; index += 1) {
    const message = messagesById[messageIds[index]];
    if (message?.role === "assistant" && message.runId === taskList.lastRunId) {
      return message.id;
    }
  }
  return undefined;
}

function withTaskItems(taskList: TaskList | undefined) {
  return taskList && taskList.items.length > 0 ? taskList : undefined;
}

function taskItemTone(status: TaskList["items"][number]["status"]) {
  switch (status) {
    case "done":
      return "text-emerald-600 line-through decoration-emerald-500/70 dark:text-emerald-400";
    case "doing":
      return "text-accent";
    case "cancelled":
      return "text-muted-foreground line-through";
    default:
      return "text-foreground";
  }
}

function taskItemStatusLabel(status: TaskList["items"][number]["status"]) {
  switch (status) {
    case "todo":
      return "待办";
    case "doing":
      return "进行中";
    case "done":
      return "完成";
    case "cancelled":
      return "已取消";
    default:
      return status;
  }
}

function TaskListCard({ taskList, className }: { taskList: TaskList; className?: string }) {
  const [open, setOpen] = useState(false);
  const doneCount = taskList.items.filter((item) => item.status === "done").length;
  return (
    <div className={cn("overflow-hidden rounded-lg border border-border/45 bg-panel/55 shadow-sm animate-rise-in", className)}>
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex w-full items-center gap-2.5 px-3 py-2 text-left transition hover:bg-muted/35"
      >
        <CheckCircle2 className="size-3.5 shrink-0 text-accent" />
        <div className="min-w-0 flex-1 truncate text-[13px] font-semibold leading-5">{taskList.title || "任务清单"}</div>
        <div className="shrink-0 text-[10px] leading-4 text-muted-foreground">
          {doneCount}/{taskList.items.length} 已完成
        </div>
        <ChevronDown className={cn("size-3.5 shrink-0 text-muted-foreground transition-transform", open && "rotate-180")} />
      </button>
      {open && (
        <div className="border-t border-border/35 px-2.5 py-2">
          <TaskListItems taskList={taskList} compact />
        </div>
      )}
    </div>
  );
}

function TaskListPanel({ taskList }: { taskList: TaskList }) {
  const doneCount = taskList.items.filter((item) => item.status === "done").length;
  return (
    <div className="rounded-lg border border-border/50 bg-panel/70 px-3 py-2.5">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <div className="truncate text-[13px] font-semibold leading-5">{taskList.title || "任务清单"}</div>
        <div className="shrink-0 text-[10px] leading-4 text-muted-foreground">
          {doneCount}/{taskList.items.length} 已完成
        </div>
      </div>
      <div>
        <TaskListItems taskList={taskList} compact />
      </div>
    </div>
  );
}

function SubagentPanel({ runs }: { runs: SubagentRun[] }) {
  if (runs.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm text-muted-foreground">
        当前会话还没有运行时子智能体。
      </div>
    );
  }
  const sorted = [...runs].sort((left, right) => {
    const leftActive = left.status === "queued" || left.status === "running";
    const rightActive = right.status === "queued" || right.status === "running";
    if (leftActive !== rightActive) return leftActive ? -1 : 1;
    return Date.parse(right.createdAt) - Date.parse(left.createdAt);
  });
  return (
    <div className="space-y-2">
      {sorted.map((run) => <SubagentRunCard key={run.id} run={run} allRuns={runs} />)}
    </div>
  );
}

type TraceTreeNode = TraceNode & { children: TraceTreeNode[] };

function traceStatusTone(status: string) {
  if (status === "error") return "border-destructive/30 bg-destructive/10 text-destructive";
  if (status === "running" || status === "waitingApproval") return "border-accent/35 bg-accent/10 text-accent";
  if (status === "cancelled") return "border-border/60 bg-muted/35 text-muted-foreground";
  return "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300";
}

function traceDuration(node: TraceNode) {
  const end = node.finishedAt ? Date.parse(node.finishedAt) : Date.now();
  const start = Date.parse(node.startedAt);
  if (!Number.isFinite(start) || !Number.isFinite(end)) return "";
  const ms = Math.max(0, end - start);
  return ms < 1000 ? `${ms}ms` : `${(ms / 1000).toFixed(1)}s`;
}

function traceStatusDotTone(status: string) {
  if (status === "error") return "bg-destructive";
  if (status === "running" || status === "waitingApproval") return "bg-accent";
  if (status === "cancelled") return "bg-muted-foreground/45";
  return "bg-emerald-500";
}

function buildTraceTree(nodes: TraceNode[]) {
  const byId = new Map<string, TraceTreeNode>();
  for (const node of nodes) byId.set(node.id, { ...node, children: [] });
  const roots: TraceTreeNode[] = [];
  for (const node of byId.values()) {
    const parent = node.parentId ? byId.get(node.parentId) : undefined;
    if (parent) parent.children.push(node);
    else roots.push(node);
  }
  const sortTree = (items: TraceTreeNode[]) => {
    items.sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt));
    items.forEach((item) => sortTree(item.children));
  };
  sortTree(roots);
  return roots;
}

function tracePackage(nodes: TraceNode[], node?: TraceNode) {
  if (!node) return nodes;
  const byId = new Map(nodes.map((item) => [item.id, item]));
  const selected = new Set<string>();
  let cursor: TraceNode | undefined = node;
  while (cursor) {
    selected.add(cursor.id);
    cursor = cursor.parentId ? byId.get(cursor.parentId) : undefined;
  }
  const collectChildren = (id: string) => {
    for (const child of nodes.filter((item) => item.parentId === id)) {
      if (selected.has(child.id)) continue;
      selected.add(child.id);
      collectChildren(child.id);
    }
  };
  collectChildren(node.id);
  return nodes.filter((item) => selected.has(item.id));
}

type AppTreeNode = {
  id: string;
  label: string;
  meta?: string;
  status?: string;
  selectable?: boolean;
  action?: React.ReactNode;
  onSelect?: () => void;
  children?: AppTreeNode[];
};

function AppTreeNodeRenderer({ node, style }: NodeRendererProps<AppTreeNode>) {
  const data = node.data;
  const status = data.status ?? "done";
  return (
    <div style={style} className="px-1">
      <div className="py-px">
        <div
          className={cn(
            "grid min-h-[34px] grid-cols-[18px_8px_minmax(0,1fr)_auto] items-center gap-2 rounded-md border border-transparent px-1.5 py-1 transition hover:bg-muted/35",
            node.isSelected && data.selectable !== false && "border-accent/35 bg-accent/[0.08]",
            status === "error" && "bg-destructive/[0.035] text-destructive",
          )}
        >
          {node.isLeaf ? (
            <span className="size-[18px] shrink-0" />
          ) : (
            <button
              type="button"
              className="flex size-[18px] shrink-0 items-center justify-center rounded text-muted-foreground transition hover:bg-muted/50 hover:text-foreground"
              onClick={(event) => {
                event.stopPropagation();
                node.toggle();
              }}
              aria-label={node.isOpen ? "折叠节点" : "展开节点"}
            >
              {node.isOpen ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
            </button>
          )}
          <span className={cn("size-1.5 rounded-full", traceStatusDotTone(status))} />
          <button
            type="button"
            className="min-w-0 text-left"
            onClick={() => {
              if (data.selectable === false) {
                if (!node.isLeaf) node.toggle();
                return;
              }
              node.select();
              data.onSelect?.();
            }}
          >
            <span className="block truncate text-[12px] font-medium leading-4 text-foreground">{data.label}</span>
            {data.meta && <span className="block truncate text-[10px] leading-3 text-muted-foreground/90">{data.meta}</span>}
          </button>
          {data.action}
        </div>
      </div>
    </div>
  );
}

function AppFileTree({
  data,
  height,
  selection,
  className,
}: {
  data: AppTreeNode[];
  height: number | string;
  selection?: string;
  className?: string;
}) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [measuredHeight, setMeasuredHeight] = useState(typeof height === "number" ? height : 360);
  useEffect(() => {
    if (typeof height === "number") {
      setMeasuredHeight(height);
      return;
    }
    const element = containerRef.current;
    if (!element) return;
    const update = () => setMeasuredHeight(Math.max(120, Math.floor(element.getBoundingClientRect().height)));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(element);
    return () => observer.disconnect();
  }, [height]);
  return (
    <div ref={containerRef} className={cn("h-full min-h-0 w-full", className)}>
      <Tree<AppTreeNode>
        data={data}
        width="100%"
        height={measuredHeight}
        rowHeight={36}
        indent={18}
        overscanCount={8}
        openByDefault
        selection={selection}
        disableDrag
        disableEdit
      >
        {AppTreeNodeRenderer}
      </Tree>
    </div>
  );
}

function traceNodeDetailJson(node: TraceNode) {
  return {
    node: {
      id: node.id,
      traceId: node.traceId,
      parentId: node.parentId,
      conversationId: node.conversationId,
      runId: node.runId,
      messageId: node.messageId,
      relatedId: node.relatedId,
      nodeType: node.nodeType,
      label: node.label,
      status: node.status,
      startedAt: node.startedAt,
      finishedAt: node.finishedAt,
      duration: traceDuration(node),
    },
    payload: {
      input: node.inputJson ?? null,
      output: node.outputJson ?? null,
      error: node.error ?? null,
      metadata: node.metadataJson ?? null,
    },
  };
}

function truncatePreviewText(value: string, max = 100) {
  const normalized = value.replace(/\s+/g, " ").trim();
  return normalized.length > max ? `${normalized.slice(0, max)}...` : normalized;
}

function traceOutputPreview(value: unknown): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value === "string") return truncatePreviewText(value);
  if (typeof value !== "object") return truncatePreviewText(String(value));
  const record = value as Record<string, unknown>;
  for (const key of ["content", "text", "result", "response", "message", "preview"]) {
    const candidate = record[key];
    if (typeof candidate === "string" && candidate.trim()) return truncatePreviewText(candidate);
  }
  return truncatePreviewText(JSON.stringify(value));
}

function TraceDetailPanel({ node }: { node?: TraceNode }) {
  if (!node) {
    return (
      <div className="rounded-lg border border-dashed border-border/45 bg-muted/10 px-3 py-3 text-xs text-muted-foreground">
        选择上方节点查看 trace JSON。
      </div>
    );
  }
  const detail = traceNodeDetailJson(node);
  const outputPreview = traceOutputPreview(node.outputJson);
  const copyDetail = () => {
    void navigator.clipboard.writeText(JSON.stringify(detail, null, 2));
  };
  return (
    <div className="space-y-2">
      <div className="space-y-2">
        <TraceJsonSection title="Node" value={detail.node} />
        <TraceJsonSection title="Input" value={node.inputJson} />
        {outputPreview && <TraceJsonSection title="Output Preview" value={outputPreview} />}
        <TraceJsonSection title="Output" value={node.outputJson} />
        {node.error && <TraceJsonSection title="Error" value={node.error} tone="error" />}
        <TraceJsonSection title="Metadata" value={node.metadataJson} />
      </div>
      <button type="button" className="sr-only" onClick={copyDetail} aria-label="复制节点详情" />
    </div>
  );
}

function TraceJsonSection({ title, value, tone }: { title: string; value: unknown; tone?: "error" }) {
  if (value === undefined || value === null) return null;
  return (
    <div className={cn("overflow-hidden border-b border-border/20 pb-1.5", tone === "error" && "border-destructive/25")}>
      <div className={cn("px-1 pb-1 text-[10px] font-medium uppercase text-muted-foreground/80", tone === "error" && "text-destructive")}>
        {title}
      </div>
      <pre className={cn("max-h-48 overflow-auto rounded-md bg-muted/15 px-2 py-1.5 text-[10px] leading-4 text-muted-foreground", tone === "error" && "text-destructive")}>
        {typeof value === "string" ? value : JSON.stringify(value, null, 2)}
      </pre>
    </div>
  );
}

function traceNodeToTreeItem(node: TraceTreeNode, allNodes: TraceNode[], onSelect: (node: TraceNode) => void): AppTreeNode {
  const copyNode = () => {
    void navigator.clipboard.writeText(JSON.stringify(tracePackage(allNodes, node), null, 2));
  };
  return {
    id: node.id,
    label: node.label,
    meta: `${node.nodeType}${node.relatedId ? ` · ${node.relatedId}` : ""}`,
    status: node.status,
    onSelect: () => onSelect(node),
    action: (
        <div className="flex items-center gap-1">
          <span className="w-9 text-right text-[10px] text-muted-foreground">{traceDuration(node)}</span>
          <button
            type="button"
            className="flex size-5 items-center justify-center rounded text-muted-foreground/70 transition hover:bg-muted/50 hover:text-foreground"
            onClick={(event) => {
              event.stopPropagation();
              copyNode();
            }}
            title="复制 trace"
            aria-label="复制 trace"
          >
            <Copy className="size-3.5" />
          </button>
        </div>
    ),
    children: node.children.map((child) => traceNodeToTreeItem(child, allNodes, onSelect)),
  };
}

function traceRunInputPreview(run: TraceBrowserRun) {
  const root = run.nodes.find((node) => node.nodeType === "run") ?? run.nodes[0];
  const input = root?.inputJson;
  if (!input || typeof input !== "object" || Array.isArray(input)) return "";
  const prompt = (input as { prompt?: unknown }).prompt;
  return typeof prompt === "string" ? prompt : "";
}

function TracePanel({ nodes, activeRunId }: { nodes: TraceNode[]; activeRunId?: string }) {
  const [selectedNodeId, setSelectedNodeId] = useState<string | undefined>();
  const runGroups = useMemo(() => {
    const groups = new Map<string, TraceNode[]>();
    for (const node of nodes) {
      const runId = node.runId ?? node.traceId;
      groups.set(runId, [...(groups.get(runId) ?? []), node]);
    }
    return [...groups.entries()]
      .map(([runId, items]) => {
        const sorted = [...items].sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt));
        const root = sorted.find((node) => node.nodeType === "run");
        const status = root?.status ?? sorted[sorted.length - 1]?.status ?? "done";
        const startedAt = sorted[0]?.startedAt ?? "";
        const lastFinished = [...sorted].reverse().find((node) => node.finishedAt);
        const finishedAt = root?.finishedAt ?? lastFinished?.finishedAt;
        return { runId, nodes: sorted, roots: buildTraceTree(sorted), status, startedAt, finishedAt };
      })
      .sort((left, right) => Date.parse(right.startedAt) - Date.parse(left.startedAt));
  }, [nodes]);
  const selectedNode = useMemo(() => {
    if (selectedNodeId) {
      const existing = nodes.find((node) => node.id === selectedNodeId);
      if (existing) return existing;
    }
    const activeGroup = runGroups.find((group) => group.runId === activeRunId) ?? runGroups[0];
    return activeGroup?.nodes.find((node) => node.nodeType === "run") ?? activeGroup?.nodes[0];
  }, [activeRunId, nodes, runGroups, selectedNodeId]);
  useEffect(() => {
    if (!selectedNodeId && selectedNode) setSelectedNodeId(selectedNode.id);
    if (selectedNodeId && !nodes.some((node) => node.id === selectedNodeId)) setSelectedNodeId(selectedNode?.id);
  }, [nodes, selectedNode, selectedNodeId]);
  const copyAll = () => {
    void navigator.clipboard.writeText(JSON.stringify(nodes, null, 2));
  };
  if (nodes.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm text-muted-foreground">
        当前会话还没有 trace。
      </div>
    );
  }
  return (
    <div className="space-y-3">
      <div className="grid min-h-8 grid-cols-[minmax(0,1fr)_28px] items-center gap-2">
        <div className="min-w-0 truncate text-xs text-muted-foreground">{runGroups.length} 轮 trace</div>
        <button
          type="button"
          className="flex size-7 shrink-0 items-center justify-center rounded-md text-muted-foreground transition hover:bg-muted/50 hover:text-foreground"
          onClick={copyAll}
          title="复制全部 trace"
          aria-label="复制全部 trace"
        >
          <Copy className="size-3.5" />
        </button>
      </div>
      {runGroups.map((group) => (
        <TraceRunGroup
          key={group.runId}
          group={group}
          active={group.runId === activeRunId}
          selectedNodeId={selectedNode?.id}
          onSelectNode={(node) => setSelectedNodeId(node.id)}
        />
      ))}
      <TraceDetailPanel node={selectedNode} />
    </div>
  );
}

function TraceRunGroup({
  group,
  active,
  selectedNodeId,
  onSelectNode,
}: {
  group: {
    runId: string;
    nodes: TraceNode[];
    roots: TraceTreeNode[];
    status: string;
    startedAt: string;
    finishedAt?: string;
  };
  active: boolean;
  selectedNodeId?: string;
  onSelectNode: (node: TraceNode) => void;
}) {
  const [open, setOpen] = useState(active);
  const copyRun = () => {
    void navigator.clipboard.writeText(JSON.stringify(group.nodes, null, 2));
  };
  const duration = traceDuration({
    ...group.nodes[0],
    startedAt: group.startedAt,
    finishedAt: group.finishedAt,
  });
  const treeData = group.roots.map((node) => traceNodeToTreeItem(node, group.nodes, onSelectNode));
  return (
    <div
      className={cn(
        "relative rounded-lg border border-border/25 bg-panel/10 py-1.5 transition hover:border-border/45 hover:bg-muted/10",
        active && "border-accent/30 bg-accent/[0.025] before:absolute before:bottom-2 before:left-0 before:top-2 before:w-px before:bg-accent/65",
      )}
    >
      <div className="group grid min-h-8 grid-cols-[18px_8px_minmax(0,1fr)_38px_24px] items-center gap-2 px-2 py-1">
        <button
          type="button"
          className="flex size-[18px] items-center justify-center rounded text-muted-foreground transition hover:bg-muted/50 hover:text-foreground"
          onClick={() => setOpen((value) => !value)}
          aria-label={open ? "折叠运行 trace" : "展开运行 trace"}
        >
          {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
        </button>
        <span className={cn("size-1.5 rounded-full", traceStatusDotTone(group.status))} />
        <button type="button" className="min-w-0 text-left" onClick={() => setOpen((value) => !value)}>
          <span className="block truncate text-[12px] font-medium leading-4 text-foreground">{group.runId}</span>
          <span className="block truncate text-[10px] leading-3 text-muted-foreground/90">
            {formatTime(group.startedAt)}
            {active ? " · 当前" : ""}
          </span>
        </button>
        <span className="text-right text-[10px] text-muted-foreground">{duration}</span>
        <button
          type="button"
          className="flex size-5 items-center justify-center rounded text-muted-foreground/70 transition hover:bg-muted/50 hover:text-foreground"
          onClick={(event) => {
            event.stopPropagation();
            copyRun();
          }}
          title="复制本轮 trace"
          aria-label="复制本轮 trace"
        >
          <Copy className="size-3.5" />
        </button>
      </div>
      {open && (
        <div className="mt-1 px-2 pb-1">
          <AppFileTree
            data={treeData}
            height={Math.min(360, Math.max(72, treeData.length * 36 + 48))}
            selection={selectedNodeId}
          />
        </div>
      )}
    </div>
  );
}

type TraceBrowserGroup = {
  conversation: Conversation;
  messages: Message[];
  nodes: TraceNode[];
  runs: {
    runId: string;
    nodes: TraceNode[];
    roots: TraceTreeNode[];
    startedAt: string;
    status: string;
  }[];
};

type TraceBrowserRun = TraceBrowserGroup["runs"][number] & {
  conversation: Conversation;
};

function TraceBrowserPanel({
  traceNodesByConversationId,
}: {
  traceNodesByConversationId: Record<string, TraceNode[]>;
}) {
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [selectedRunId, setSelectedRunId] = useState<string | undefined>();
  const [selectedNodeId, setSelectedNodeId] = useState<string | undefined>();
  const pageSize = 20;
  const traceSearchQuery = useQuery({
    queryKey: ["trace-search", query.trim(), page],
    queryFn: () => commands.searchTraceNodes(query.trim(), pageSize, page * pageSize),
  });
  const searchResult = traceSearchQuery.data;

  const groups = useMemo<TraceBrowserGroup[]>(() => {
    return (searchResult?.items ?? [])
      .map((item) => {
        const conversation = item.conversation;
        const nodes = item.nodes;
        const runMap = new Map<string, TraceNode[]>();
        for (const node of nodes) {
          const runId = node.runId ?? node.traceId;
          runMap.set(runId, [...(runMap.get(runId) ?? []), node]);
        }
        const runs = [...runMap.entries()]
          .map(([runId, runNodes]) => {
            const sorted = [...runNodes].sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt));
            const root = sorted.find((node) => node.nodeType === "run");
            return {
              runId,
              nodes: sorted,
              roots: buildTraceTree(sorted),
              startedAt: sorted[0]?.startedAt ?? conversation.updatedAt,
              status: root?.status ?? sorted[sorted.length - 1]?.status ?? "done",
            };
          })
          .sort((left, right) => Date.parse(right.startedAt) - Date.parse(left.startedAt));
        return { conversation, messages: [], nodes, runs };
      })
      .filter((group) => group.runs.length > 0);
  }, [searchResult]);

  const selectedNode = useMemo(() => {
    if (selectedNodeId) {
      for (const group of groups) {
        const node = group.nodes.find((item) => item.id === selectedNodeId);
        if (node) return node;
      }
      for (const nodes of Object.values(traceNodesByConversationId)) {
        const node = nodes.find((item) => item.id === selectedNodeId);
        if (node) return node;
      }
    }
    const selectedRun = groups.flatMap((group) => group.runs).find((run) => run.runId === selectedRunId);
    return selectedRun?.nodes[0];
  }, [groups, selectedNodeId, selectedRunId, traceNodesByConversationId]);
  const runs = useMemo<TraceBrowserRun[]>(
    () => groups.flatMap((group) => group.runs.map((run) => ({ ...run, conversation: group.conversation }))),
    [groups],
  );
  const selectedRun = runs.find((run) => run.runId === selectedRunId);
  const treeData = useMemo<AppTreeNode[]>(
    () => selectedRun?.roots.map((node) => traceNodeToTreeItem(node, selectedRun.nodes, (next) => setSelectedNodeId(next.id))) ?? [],
    [selectedRun],
  );

  useEffect(() => {
    if (!selectedRunId) return;
    if (!selectedRun) setSelectedRunId(undefined);
  }, [selectedRun, selectedRunId]);
  useEffect(() => {
    setPage(0);
    setSelectedRunId(undefined);
    setSelectedNodeId(undefined);
  }, [query]);

  const copyNodePackage = (node: TraceNode) => {
    const nodes =
      traceNodesByConversationId[node.conversationId] ??
      runs.find((run) => run.runId === node.runId)?.nodes ??
      [];
    void navigator.clipboard.writeText(JSON.stringify(tracePackage(nodes, node), null, 2));
  };

  const openRun = (run: TraceBrowserRun) => {
    setSelectedRunId(run.runId);
    setSelectedNodeId(run.nodes[0]?.id);
  };

  const closeRun = () => {
    setSelectedRunId(undefined);
    setSelectedNodeId(undefined);
  };

  return (
    <SettingsPanel wide title="Trace" description="按 trace id、会话名称或消息内容检索运行观测数据。">
      <div className="mb-3">
        <input
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="搜索 trace、会话、消息..."
          className="h-9 w-full rounded-lg border bg-panel-strong px-3 text-sm outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
        />
      </div>
      <div className="flex h-[min(580px,calc(100vh-270px))] min-h-[430px] flex-col overflow-hidden rounded-xl border bg-background/55">
        {!selectedRun ? (
          <>
            <div className="min-h-0 flex-1 overflow-auto">
            {traceSearchQuery.isLoading ? (
              <div className="m-3 rounded-lg border border-dashed bg-muted/20 px-3 py-4 text-sm text-muted-foreground">
                正在搜索 trace...
              </div>
            ) : runs.length === 0 ? (
              <div className="m-3 rounded-lg border border-dashed bg-muted/20 px-3 py-4 text-sm text-muted-foreground">
                没有匹配的 trace。
              </div>
            ) : (
              <table className="w-full table-fixed text-left text-sm">
                <thead className="sticky top-0 z-10 border-b bg-background/95 text-xs text-muted-foreground backdrop-blur">
                  <tr>
                    <th className="w-[22.5%] px-2 py-2 font-medium">Run</th>
                    <th className="w-[22.5%] px-2 py-2 font-medium">请求时间</th>
                    <th className="w-[22.5%] px-2 py-2 font-medium">请求内容</th>
                    <th className="w-[22.5%] px-2 py-2 font-medium">会话</th>
                    <th className="w-[10%] px-2 py-2 text-right font-medium">状态</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => (
                    <tr
                      key={run.runId}
                      className="cursor-pointer border-b border-border/30 transition hover:bg-muted/30"
                      onClick={() => openRun(run)}
                    >
                      <td className="min-w-0 px-2 py-2">
                        <CompactIdText value={run.runId} className="font-mono text-xs text-foreground" />
                        <CompactIdText value={run.nodes[0]?.traceId} className="text-xs text-muted-foreground" />
                      </td>
                      <td className="whitespace-nowrap px-2 py-2 text-xs text-muted-foreground">{formatDateTime(run.startedAt)}</td>
                      <td className="min-w-0 px-2 py-2">
                        <TooltipText value={traceRunInputPreview(run)} className="block min-w-0 truncate text-sm text-foreground">
                          {traceRunInputPreview(run) || "无输入"}
                        </TooltipText>
                      </td>
                      <td className="min-w-0 px-2 py-2">
                        <TooltipText value={run.conversation.title} className="block min-w-0 truncate font-medium text-foreground">
                          {run.conversation.title}
                        </TooltipText>
                        <CompactIdText value={run.conversation.id} className="text-xs text-muted-foreground" />
                      </td>
                      <td className="px-2 py-2 text-right">
                        <span className={cn("inline-flex rounded-full border px-2 py-0.5 text-xs", traceStatusTone(run.status))}>
                          {run.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            </div>
            <div className="flex items-center justify-between border-t px-3 py-2 text-xs text-muted-foreground">
            <span>{searchResult?.total ?? 0} runs</span>
            <div className="flex items-center gap-1">
              <Button size="sm" variant="ghost" disabled={page === 0 || traceSearchQuery.isFetching} onClick={() => setPage((value) => Math.max(0, value - 1))}>
                上页
              </Button>
              <span className="px-1">{page + 1}</span>
              <Button
                size="sm"
                variant="ghost"
                disabled={traceSearchQuery.isFetching || ((page + 1) * pageSize >= (searchResult?.total ?? 0))}
                onClick={() => setPage((value) => value + 1)}
              >
                下页
              </Button>
            </div>
            </div>
          </>
        ) : (
          <div className="grid min-h-0 flex-1 grid-cols-[340px_minmax(0,1fr)]">
            <aside className="flex min-h-0 flex-col border-r">
              <div className="flex items-center justify-between gap-2 border-b px-3 py-2">
                <button type="button" className="inline-flex items-center gap-1.5 text-sm text-muted-foreground transition hover:text-foreground" onClick={closeRun}>
                  <ArrowLeft className="size-3.5" />
                  返回 runs
                </button>
                <Button size="sm" variant="ghost" onClick={() => void navigator.clipboard.writeText(JSON.stringify(selectedRun.nodes, null, 2))}>
                  <Copy className="size-3.5" />
                  复制本轮
                </Button>
              </div>
              <div className="min-h-0 flex-1 px-3 py-2">
                <AppFileTree data={treeData} height="100%" selection={selectedNode?.id} />
              </div>
            </aside>
            <section className="min-h-0 overflow-y-auto p-3">
          {selectedNode ? (
            <div className="space-y-2">
              <div className="grid grid-cols-[minmax(0,1fr)_auto] items-start gap-3 border-b border-border/35 pb-2">
                <div className="min-w-0 max-w-[min(100%,34rem)]">
                  <div className="truncate text-sm font-semibold">{selectedNode.label}</div>
                  <div className="truncate text-xs text-muted-foreground">{selectedNode.id}</div>
                </div>
                <Button size="sm" variant="ghost" className="shrink-0 whitespace-nowrap" onClick={() => copyNodePackage(selectedNode)}>
                  <Copy className="size-3.5" />
                  复制 trace
                </Button>
              </div>
              <TraceDetailPanel node={selectedNode} />
            </div>
          ) : (
            <div className="rounded-lg border border-dashed bg-muted/20 px-4 py-6 text-sm text-muted-foreground">
              选择左侧 trace 节点查看详情。
            </div>
          )}
            </section>
          </div>
        )}
      </div>
    </SettingsPanel>
  );
}

type ActiveDocumentNode = {
  id?: string;
  title: string;
  action: string;
  status: string;
  createdAt: string;
  updatedAt: string;
  deleted: boolean;
  createdCount: number;
  readCount: number;
  updateCount: number;
  deleteCount: number;
};

type ActiveDocumentCollectionNode = {
  id?: string;
  name: string;
  action: string;
  status: string;
  updatedAt: string;
  documents: ActiveDocumentNode[];
};

function documentActivityMarkerLabel(action: string) {
  switch (action) {
    case "create_document":
      return "新";
    case "update_document":
    case "patch_document":
      return "改";
    case "delete_document":
      return "删";
    case "read_document":
      return "读";
    default:
      return "触";
  }
}

function documentActivityBadgeTone(action: string, status: string) {
  if (status === "error") return "border-destructive/30 bg-destructive/10 text-destructive";
  switch (action) {
    case "create_document":
      return "border-emerald-500/35 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300";
    case "update_document":
    case "patch_document":
      return "border-accent/35 bg-accent/10 text-accent";
    case "delete_document":
      return "border-destructive/35 bg-destructive/10 text-destructive";
    default:
      return "border-border/60 bg-muted/35 text-muted-foreground";
  }
}

function recordDocumentActivityCount(
  stats: Pick<ActiveDocumentNode, "createdCount" | "readCount" | "updateCount" | "deleteCount">,
  action: string,
) {
  switch (action) {
    case "create_document":
      stats.createdCount += 1;
      break;
    case "read_document":
      stats.readCount += 1;
      break;
    case "update_document":
    case "patch_document":
      stats.updateCount += 1;
      break;
    case "delete_document":
      stats.deleteCount += 1;
      break;
  }
}

function buildActiveDocumentCollections(activities: DocumentActivity[]) {
  const collections = new Map<string, ActiveDocumentCollectionNode>();
  const documents = new Map<string, ActiveDocumentNode>();
  const documentCollectionKeys = new Map<string, string>();
  const relevant = activities
    .filter((activity) => activity.collectionId || activity.documentId)
    .sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt));

  for (const activity of relevant) {
    const collectionKey = activity.collectionId ?? `collection:${activity.collectionName ?? "unknown"}`;
    const collection = collections.get(collectionKey) ?? {
      id: activity.collectionId,
      name: activity.collectionName || "未命名文档集合",
      action: activity.action,
      status: activity.status,
      updatedAt: activity.updatedAt,
      documents: [],
    };
    collection.name = activity.collectionName || collection.name;
    if (Date.parse(activity.updatedAt) >= Date.parse(collection.updatedAt)) {
      collection.action = activity.action;
      collection.status = activity.status;
      collection.updatedAt = activity.updatedAt;
    }
    collections.set(collectionKey, collection);

    if (activity.documentId || activity.documentTitle) {
      const documentKey = activity.documentId ?? `${collectionKey}:${activity.documentTitle}`;
      const existing = documents.get(documentKey) ?? {
        id: activity.documentId,
        title: activity.documentTitle || "未命名文档",
        action: activity.action,
        status: activity.status,
        createdAt: activity.documentCreatedAt || activity.createdAt,
        updatedAt: activity.updatedAt,
        deleted: activity.action === "delete_document",
        createdCount: 0,
        readCount: 0,
        updateCount: 0,
        deleteCount: 0,
      };
      existing.id = activity.documentId ?? existing.id;
      existing.title = activity.documentTitle || existing.title;
      existing.createdAt = activity.documentCreatedAt || existing.createdAt;
      recordDocumentActivityCount(existing, activity.action);
      if (Date.parse(activity.updatedAt) >= Date.parse(existing.updatedAt)) {
        existing.action = activity.action;
        existing.status = activity.status;
        existing.updatedAt = activity.updatedAt;
        existing.deleted = activity.action === "delete_document";
      }
      documents.set(documentKey, existing);
      documentCollectionKeys.set(documentKey, collectionKey);
    }
  }

  for (const [documentKey, document] of documents.entries()) {
    const collectionKey = documentCollectionKeys.get(documentKey);
    if (!collectionKey) continue;
    const collection = collections.get(collectionKey);
    if (!collection) continue;
    collection.documents.push(document);
  }

  return [...collections.values()]
    .map((collection) => ({
      ...collection,
      documents: collection.documents.sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt)),
    }))
    .sort((left, right) => Date.parse(right.updatedAt) - Date.parse(left.updatedAt));
}

function DocumentPanelJumpButton({
  label,
  onClick,
}: {
  label: string;
  onClick: () => void;
}) {
  return (
    <Tooltip.Provider delayDuration={180}>
      <Tooltip.Root>
        <Tooltip.Trigger asChild>
          <button
            type="button"
            className="flex size-6 shrink-0 items-center justify-center rounded-md text-muted-foreground transition hover:bg-muted/50 hover:text-accent"
            onClick={(event) => {
              event.stopPropagation();
              onClick();
            }}
            aria-label={label}
          >
            <ExternalLink className="size-3.5" />
          </button>
        </Tooltip.Trigger>
        <Tooltip.Portal>
          <Tooltip.Content
            side="left"
            sideOffset={8}
            className="z-[90] max-w-[260px] rounded-lg border border-border/70 bg-panel-strong px-3 py-2 text-xs leading-5 text-foreground shadow-xl"
          >
            模型触达；全部见文档库。
            <Tooltip.Arrow className="fill-panel-strong" />
          </Tooltip.Content>
        </Tooltip.Portal>
      </Tooltip.Root>
    </Tooltip.Provider>
  );
}

function DocumentOperationMarkers({ document }: { document: ActiveDocumentNode }) {
  const markers = [
    document.createdCount > 0 && { key: "create", label: "新", tone: "create_document" },
    document.deleteCount > 0 && { key: "delete", label: "删", tone: "delete_document" },
    document.readCount > 0 && { key: "read", label: `读${document.readCount}`, tone: "read_document" },
    document.updateCount > 0 && { key: "update", label: `改${document.updateCount}`, tone: "update_document" },
  ].filter(Boolean) as { key: string; label: string; tone: string }[];
  const visibleMarkers =
    markers.length > 0
      ? markers
      : [{ key: "touch", label: documentActivityMarkerLabel(document.action), tone: document.action }];
  if (document.status === "error") {
    visibleMarkers.unshift({ key: "error", label: "错", tone: document.action });
  }
  return (
    <span className="flex shrink-0 items-center gap-1">
      {visibleMarkers.map((marker) => (
        <span
          key={marker.key}
          className={cn(
            "rounded-full border px-1.5 py-0.5 text-[10px] leading-3",
            documentActivityBadgeTone(marker.tone, marker.key === "error" ? "error" : document.status),
          )}
        >
          {marker.label}
        </span>
      ))}
    </span>
  );
}

function ActiveDocumentPanel({
  activities,
  onOpenDocumentPreview,
  onOpenDocumentLibrary,
}: {
  activities: DocumentActivity[];
  onOpenDocumentPreview: (target: DocumentPreviewTarget) => void;
  onOpenDocumentLibrary: (focus?: Omit<DocumentLibraryFocus, "focusKey">) => void;
}) {
  const collections = useMemo(() => buildActiveDocumentCollections(activities), [activities]);
  const treeData = useMemo<AppTreeNode[]>(
    () =>
      collections.map((collection) => ({
        id: `collection:${collection.id ?? collection.name}`,
        label: collection.name,
        meta: `collection · ${collection.documents.length} docs · ${formatTime(collection.updatedAt)}`,
        status: collection.status,
        action: (
          <DocumentPanelJumpButton
            label="在文档库中查看集合"
            onClick={() => onOpenDocumentLibrary({ collectionId: collection.id })}
          />
        ),
        children: collection.documents.map((document) => ({
          id: `document:${document.id ?? document.title}`,
          label: document.title,
          meta: `document · ${formatTime(document.updatedAt)}`,
          status: document.status,
          onSelect: () =>
            onOpenDocumentPreview({
              documentId: document.id,
              title: document.title,
              collectionName: collection.name,
              deleted: document.deleted,
            }),
          action: <DocumentOperationMarkers document={document} />,
        })),
      })),
    [collections, onOpenDocumentLibrary, onOpenDocumentPreview],
  );

  if (collections.length === 0) {
    return (
      <div className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm text-muted-foreground">
        当前会话还没有活跃文档。
      </div>
    );
  }

  return <AppFileTree data={treeData} height="100%" className="min-h-[360px]" />;
}

function DocumentPreviewDialog({
  preview,
  onOpenChange,
}: {
  preview?: DocumentPreviewTarget;
  onOpenChange: (open: boolean) => void;
}) {
  const theme = useAppStore((state) => state.theme);
  const documentQuery = useQuery({
    queryKey: ["document-preview", preview?.documentId],
    enabled: Boolean(preview?.documentId && !preview.deleted),
    queryFn: () => commands.getDocument(preview!.documentId!),
  });
  const document = documentQuery.data;

  return (
    <Dialog.Root open={!!preview} onOpenChange={onOpenChange} modal={false}>
      {preview && <div className="absolute inset-0 z-[71] bg-background/75 backdrop-blur-md" />}
      <Dialog.Content
        className="absolute inset-4 z-[72] flex flex-col overflow-hidden rounded-xl border border-border/70 bg-panel-strong shadow-2xl outline-none max-sm:inset-3"
        onInteractOutside={(event) => event.preventDefault()}
      >
        <div className="flex items-start gap-3 border-b border-border/50 px-4 py-3">
          <FileText className="mt-0.5 size-4 shrink-0 text-accent" />
          <div className="min-w-0 flex-1">
            <Dialog.Title className="truncate text-sm font-semibold">{preview?.title ?? "文档"}</Dialog.Title>
            {preview?.collectionName && (
              <Dialog.Description className="mt-0.5 truncate text-xs text-muted-foreground">
                {preview.collectionName}
              </Dialog.Description>
            )}
          </div>
          <Dialog.Close asChild>
            <button
              type="button"
              className="flex size-7 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition hover:bg-muted/50 hover:text-foreground"
              aria-label="关闭文档预览"
            >
              <X className="size-4" />
            </button>
          </Dialog.Close>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
          {preview?.deleted ? (
            <div className="rounded-lg border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm leading-6 text-muted-foreground">
              该文档已删除，无法查看正文。
            </div>
          ) : preview?.documentId ? (
            documentQuery.isLoading ? (
              <div className="text-sm text-muted-foreground">正在加载文档内容...</div>
            ) : document ? (
              <div>
                {document.summary && (
                  <div className="mb-3 rounded-lg border border-border/45 bg-muted/25 px-3 py-2 text-xs leading-5 text-muted-foreground">
                    {document.summary}
                  </div>
                )}
                <div className="markdown-body text-sm">
                  <XMarkdown
                    className={cn(theme === "dark" ? "x-markdown-dark" : "x-markdown-light")}
                    content={document.content}
                  />
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm leading-6 text-muted-foreground">
                没有找到该文档，可能已经被删除。
              </div>
            )
          ) : (
            <div className="rounded-lg border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm leading-6 text-muted-foreground">
              该条目没有可读取的文档正文。
            </div>
          )}
        </div>
      </Dialog.Content>
    </Dialog.Root>
  );
}

function TaskListItems({ taskList, compact = false }: { taskList: TaskList; compact?: boolean }) {
  return (
    <div className={cn("space-y-1.5", compact && "space-y-1")}>
      {taskList.items.map((item, index) => (
        <div
          key={item.id}
          className={cn(
            "flex items-center gap-2 rounded-md border border-transparent px-2 py-1",
            compact ? "bg-background/28" : "bg-background/30",
          )}
        >
          <div className="min-w-0 flex-1 truncate">
            <div className={cn("truncate text-[12px] leading-5", taskItemTone(item.status))}>
              <span className="mr-1.5 text-muted-foreground/80">{index + 1}.</span>
              {item.content}
            </div>
          </div>
          <div className="shrink-0 text-[9px] uppercase tracking-[0.08em] text-muted-foreground/70">
            {taskItemStatusLabel(item.status)}
          </div>
        </div>
      ))}
    </div>
  );
}

function mcpStatusLabel(status: McpServerConfig["status"]) {
  switch (status) {
    case "running":
      return "运行中";
    case "error":
      return "错误";
    case "stopped":
      return "已停止";
    default:
      return status;
  }
}

function defaultProviderModelConfig(enabled = true): ProviderModelConfig {
  return {
    enabled,
    defaultMode: "normal",
    normalEnabled: true,
    thinkingEnabled: false,
    reservedOutputTokens: 4096,
    reservedCompressionTokens: 2048,
    pricing: {},
    pricingSource: "manual",
    normal: {},
    thinking: { disableThinking: false },
  };
}

function providerModelConfig(provider: ProviderConfig, modelId: string): ProviderModelConfig {
  return provider.modelConfigs?.[modelId] ?? defaultProviderModelConfig(provider.modelStates?.[modelId] ?? true);
}

function aiAssistAvailability(systemConfig: SystemConfig | undefined, providers: ProviderConfig[]) {
  if (!systemConfig?.systemProviderId || !systemConfig.systemModelId) return "请先在系统配置中选择系统模型。";
  const provider = providers.find((item) => item.id === systemConfig.systemProviderId);
  if (!provider) return "系统模型的供应商不存在。";
  if (!provider.enabled) return "系统模型的供应商已禁用。";
  if (!provider.apiKey) return "系统模型的供应商缺少 API 密钥。";
  if (!providerModelConfig(provider, systemConfig.systemModelId).enabled) return "系统模型已禁用。";
  return undefined;
}

type AiPreviewState = {
  title: string;
  text: string;
  onReplace: () => void;
  onAppend?: () => void;
};

function Inspector({
  providers,
  agents,
  servers,
  onProviderSaved,
  onAgentSaved,
  onAgentDeleted,
  onMcpServerSaved,
  onMcpServerDeleted,
  traceNodesByConversationId,
  onSystemConfigDirtyChange,
}: {
  providers: ReturnType<typeof useAppStore.getState>["providers"];
  agents: ReturnType<typeof useAppStore.getState>["agents"];
  servers: ReturnType<typeof useAppStore.getState>["mcpServers"];
  traceNodesByConversationId: Record<string, TraceNode[]>;
  onProviderSaved: (provider: ProviderConfig) => void;
  onAgentSaved: (agent: AgentDefinition) => void;
  onAgentDeleted: (agentId: string) => void;
  onMcpServerSaved: (server: McpServerConfig) => void;
  onMcpServerDeleted: (serverId: string) => void;
  onSystemConfigDirtyChange: (dirty: boolean) => void;
}) {
  const [activeSection, setActiveSection] = useState<"system" | "providers" | "agents" | "mcp" | "trace" | "appearance">("system");
  const [systemDirty, setSystemDirty] = useState(false);
  const [pendingSection, setPendingSection] = useState<typeof activeSection | undefined>();
  const [providerDraft, setProviderDraft] = useState({
    id: undefined as string | undefined,
    secretRef: undefined as string | undefined,
    enabled: true,
    modelStates: {} as Record<string, boolean>,
    modelConfigs: {} as Record<string, ProviderModelConfig>,
    providerType: "openai" as ProviderType,
    label: "",
    baseUrl: "",
    modelIds: [] as string[],
    apiKey: "",
  });
  const [providerModelInput, setProviderModelInput] = useState("");
  const [providerDialogOpen, setProviderDialogOpen] = useState(false);
  const [editingProviderModelId, setEditingProviderModelId] = useState<string | undefined>();
  const [catalogRefreshStatus, setCatalogRefreshStatus] = useState<string | undefined>();
  const [catalogRefreshing, setCatalogRefreshing] = useState(false);
  const [aiPreview, setAiPreview] = useState<AiPreviewState | undefined>();
  const [aiAssistLoading, setAiAssistLoading] = useState<string | undefined>();
  const [agentDialogOpen, setAgentDialogOpen] = useState(false);
  const [mcpDialogOpen, setMcpDialogOpen] = useState(false);
  const [mcpPreview, setMcpPreview] = useState<{ title: string; value: unknown } | undefined>();
  const [collapsedMcpServers, setCollapsedMcpServers] = useState<Record<string, boolean>>({});
  const [mcpDraft, setMcpDraft] = useState({
    id: undefined as string | undefined,
    name: "",
    transport: "stdio" as McpServerConfig["transport"],
    command: "",
    args: "",
    env: "",
    url: "",
    headers: "{}",
    enabled: true,
  });
  const [agentDraft, setAgentDraft] = useState<AgentDefinition>({
    id: "",
    slug: "",
    name: "",
    description: "",
    prompt: "",
    toolAccess: "none",
    builtIn: false,
    enabled: true,
    createdAt: "",
    updatedAt: "",
  });
  const sections = [
    { id: "system" as const, label: "系统配置", icon: Settings2 },
    { id: "providers" as const, label: "供应商", icon: Cloud },
    { id: "agents" as const, label: "智能体", icon: Bot },
    { id: "mcp" as const, label: "工具", icon: Server },
    { id: "trace" as const, label: "Trace", icon: Activity },
    { id: "appearance" as const, label: "外观", icon: BrainCircuit },
  ];
  const parsedModelIds = providerDraft.modelIds;
  const canSaveProvider = providerDraft.label.trim() && parsedModelIds.length > 0 && providerDraft.apiKey.trim();
  const systemConfigQuery = useQuery({
    queryKey: ["system-config"],
    queryFn: () => commands.getSystemConfig(),
  });
  const systemConfigMetaQuery = useQuery({
    queryKey: ["system-config-meta"],
    queryFn: () => commands.getSystemConfigMeta(),
  });
  const systemConfig = systemConfigQuery.data;
  const systemConfigMeta = systemConfigMetaQuery.data ?? [];
  const aiDisabledReason = aiAssistAvailability(systemConfig, providers);
  const agentTitle = agentDraft.name.trim();
  const normalizedAgentTitle = agentTitle.toLocaleLowerCase();
  const agentTitleDuplicate = agentTitle.length > 0 && agents.some(
    (agent) => agent.id !== agentDraft.id && agent.name.trim().toLocaleLowerCase() === normalizedAgentTitle,
  );
  const agentTitleError =
    agentTitle.length === 0 ? "请先填写标题。" : agentTitleDuplicate ? "已有同名智能体。" : undefined;
  const agentAiDisabledReason = agentTitleError ?? aiDisabledReason;
  const saveSystemConfig = async (payload: SystemConfig) => {
    const saved = await commands.saveSystemConfig(payload);
    await systemConfigQuery.refetch();
    setSystemDirty(false);
    onSystemConfigDirtyChange(false);
    return saved;
  };
  const saveProvider = async () => {
    if (!canSaveProvider) return;
    const provider: ProviderConfigPayload = {
      id: providerDraft.id ?? `provider_${crypto.randomUUID()}`,
      providerType: providerDraft.providerType,
      label: providerDraft.label.trim(),
      baseUrl: providerDraft.baseUrl.trim() || undefined,
      defaultModel: parsedModelIds[0],
      modelIds: parsedModelIds,
      modelStates: Object.fromEntries(parsedModelIds.map((modelId) => [modelId, providerDraft.modelConfigs[modelId]?.enabled ?? providerDraft.modelStates[modelId] ?? true])),
      modelConfigs: Object.fromEntries(parsedModelIds.map((modelId) => [modelId, providerDraft.modelConfigs[modelId] ?? defaultProviderModelConfig(providerDraft.modelStates[modelId] ?? true)])),
      enabled: providerDraft.enabled,
      secretRef: providerDraft.secretRef ?? `secret://${providerDraft.label.trim().toLowerCase().replace(/\s+/g, "-")}`,
      apiKey: providerDraft.apiKey.trim() || undefined,
    };
    const saved = await commands.saveProvider(provider);
    onProviderSaved(saved);
    setProviderDraft({
      id: undefined,
      secretRef: undefined,
      enabled: true,
      modelStates: {},
      modelConfigs: {},
      providerType: "openai",
      label: "",
      baseUrl: "",
      modelIds: [],
      apiKey: "",
    });
    setProviderModelInput("");
    setEditingProviderModelId(undefined);
    setProviderDialogOpen(false);
  };
  const editProvider = (provider: ProviderConfig) => {
    setEditingProviderModelId(undefined);
    setProviderDraft({
      id: provider.id,
      secretRef: provider.secretRef,
      enabled: provider.enabled,
      modelStates: provider.modelStates ?? {},
      modelConfigs: Object.fromEntries(
        (provider.modelIds?.length ? provider.modelIds : [provider.defaultModel]).map((modelId) => [
          modelId,
          providerModelConfig(provider, modelId),
        ]),
      ),
      providerType: provider.providerType,
      label: provider.label,
      baseUrl: provider.baseUrl ?? "",
      modelIds: provider.modelIds?.length ? provider.modelIds : [provider.defaultModel],
      apiKey: provider.apiKey ?? "",
    });
    setProviderModelInput("");
    setProviderDialogOpen(true);
  };
  const createProvider = () => {
    setEditingProviderModelId(undefined);
    setProviderDraft({
      id: undefined,
      secretRef: undefined,
      enabled: true,
      modelStates: {},
      modelConfigs: {},
      providerType: "openai",
      label: "",
      baseUrl: "",
      modelIds: [],
      apiKey: "",
    });
    setProviderModelInput("");
    setProviderDialogOpen(true);
  };
  const toggleProviderEnabled = async (provider: ProviderConfig) => {
    const saved = await commands.saveProvider({
      ...provider,
      enabled: !provider.enabled,
      apiKey: provider.apiKey,
    });
    onProviderSaved(saved);
  };
  const toggleModelEnabled = async (provider: ProviderConfig, modelId: string) => {
    const saved = await commands.saveProvider({
      ...provider,
      modelStates: {
        ...(provider.modelStates ?? {}),
        [modelId]: !(provider.modelStates?.[modelId] ?? true),
      },
      modelConfigs: {
        ...(provider.modelConfigs ?? {}),
        [modelId]: {
          ...providerModelConfig(provider, modelId),
          enabled: !providerModelConfig(provider, modelId).enabled,
        },
      },
    });
    onProviderSaved(saved);
  };
  const updateProviderDraftModelConfig = (modelId: string, updater: (config: ProviderModelConfig) => ProviderModelConfig) => {
    setProviderDraft((draft) => ({
      ...draft,
      modelConfigs: {
        ...draft.modelConfigs,
        [modelId]: updater(draft.modelConfigs[modelId] ?? defaultProviderModelConfig(draft.modelStates[modelId] ?? true)),
      },
    }));
  };
  const normalizeProviderModelIds = (modelIds: string[]) => Array.from(new Set(modelIds.map((modelId) => modelId.trim()).filter(Boolean)));
  const setProviderDraftModelIds = (nextModelIds: string[]) => {
    const uniqueModelIds = normalizeProviderModelIds(nextModelIds);
    const modelConfigs = Object.fromEntries(
      uniqueModelIds.map((modelId) => [
        modelId,
        providerDraft.modelConfigs[modelId] ?? defaultProviderModelConfig(providerDraft.modelStates[modelId] ?? true),
      ]),
    ) as Record<string, ProviderModelConfig>;
    setProviderDraft((draft) => {
      const nextConfigs = Object.fromEntries(
        uniqueModelIds.map((modelId) => [
          modelId,
          draft.modelConfigs[modelId] ?? defaultProviderModelConfig(draft.modelStates[modelId] ?? true),
        ]),
      ) as Record<string, ProviderModelConfig>;
      return {
        ...draft,
        modelIds: uniqueModelIds,
        modelConfigs: nextConfigs,
      };
    });
    void matchProviderDraftModelConfigs(uniqueModelIds, modelConfigs);
  };
  const addProviderDraftModelId = () => {
    const modelId = providerModelInput.trim();
    if (!modelId || providerDraft.modelIds.includes(modelId)) {
      setProviderModelInput("");
      return;
    }
    setProviderModelInput("");
    setProviderDraftModelIds([...providerDraft.modelIds, modelId]);
  };
  const removeProviderDraftModelId = (modelId: string) => {
    if (editingProviderModelId === modelId) setEditingProviderModelId(undefined);
    setProviderDraft((draft) => {
      const nextModelIds = draft.modelIds.filter((item) => item !== modelId);
      const nextConfigs = Object.fromEntries(
        nextModelIds.map((item) => [
          item,
          draft.modelConfigs[item] ?? defaultProviderModelConfig(draft.modelStates[item] ?? true),
        ]),
      ) as Record<string, ProviderModelConfig>;
      return {
        ...draft,
        modelIds: nextModelIds,
        modelConfigs: nextConfigs,
      };
    });
  };
  const matchProviderDraftModelConfigs = async (
    modelIds: string[],
    modelConfigs: Record<string, ProviderModelConfig>,
  ) => {
    if (modelIds.length === 0) return;
    const modelIdsKey = modelIds.join("\n");
    try {
      const matched = await commands.matchProviderModelConfigs({
        id: providerDraft.id ?? "provider_draft",
        providerType: providerDraft.providerType,
        label: providerDraft.label.trim() || "Draft provider",
        baseUrl: providerDraft.baseUrl.trim() || undefined,
        defaultModel: modelIds[0],
        modelIds,
        modelStates: Object.fromEntries(
          modelIds.map((modelId) => [modelId, modelConfigs[modelId]?.enabled ?? providerDraft.modelStates[modelId] ?? true]),
        ),
        modelConfigs,
        enabled: providerDraft.enabled,
        secretRef: providerDraft.secretRef ?? "secret://draft-provider",
        apiKey: providerDraft.apiKey.trim() || undefined,
      });
      setProviderDraft((draft) => {
        if (draft.modelIds.join("\n") !== modelIdsKey) return draft;
        return {
          ...draft,
          modelStates: matched.modelStates ?? draft.modelStates,
          modelConfigs: Object.fromEntries(
            modelIds.map((modelId) => [modelId, providerModelConfig(matched, modelId)]),
          ),
        };
      });
    } catch (error) {
      setCatalogRefreshStatus(error instanceof Error ? error.message : String(error));
    }
  };
  const refreshOpenRouterCatalog = async () => {
    if (catalogRefreshing) return;
    setCatalogRefreshing(true);
    setCatalogRefreshStatus(undefined);
    try {
      const result = await commands.refreshOpenRouterCatalog();
      result.providers.forEach(onProviderSaved);
      if (providerDraft.id) {
        const refreshed = result.providers.find((provider) => provider.id === providerDraft.id);
        if (refreshed) {
          setProviderDraft((draft) => ({
            ...draft,
            enabled: refreshed.enabled,
            modelStates: refreshed.modelStates ?? {},
            modelConfigs: Object.fromEntries(
              (refreshed.modelIds?.length ? refreshed.modelIds : [refreshed.defaultModel]).map((modelId) => [
                modelId,
                providerModelConfig(refreshed, modelId),
              ]),
            ),
            providerType: refreshed.providerType,
            label: refreshed.label,
            baseUrl: refreshed.baseUrl ?? "",
            modelIds: refreshed.modelIds?.length ? refreshed.modelIds : [refreshed.defaultModel],
            apiKey: refreshed.apiKey ?? draft.apiKey,
          }));
        }
      }
      setCatalogRefreshStatus(`已更新 ${result.modelCount} 个模型库数据。`);
    } catch (error) {
      setCatalogRefreshStatus(error instanceof Error ? error.message : String(error));
    } finally {
      setCatalogRefreshing(false);
    }
  };
  const createAgent = () => {
    setAgentDraft({
      id: `agent_${crypto.randomUUID()}`,
      slug: "",
      name: "",
      description: "",
      prompt: "",
      toolAccess: "none",
      builtIn: false,
      enabled: true,
      createdAt: "",
      updatedAt: "",
    });
    setAgentDialogOpen(true);
  };
  const editAgent = (agent: AgentDefinition) => {
    setAgentDraft(agent);
    setAgentDialogOpen(true);
  };
  const saveAgent = async () => {
    const saved = await commands.saveAgent(agentDraft);
    onAgentSaved(saved);
    setAgentDialogOpen(false);
  };
  const generateAgentAssist = async (kind: AiAssistGeneratePayload["kind"]) => {
    if (agentAiDisabledReason || aiAssistLoading) return;
    setAiAssistLoading(kind);
    try {
      const result = await commands.aiAssistGenerate({
        kind,
        title: agentDraft.name,
        description: agentDraft.description,
        prompt: agentDraft.prompt,
      });
      const targetHasContent =
        kind === "agentDescription"
          ? (agentDraft.description ?? "").trim().length > 0
          : agentDraft.prompt.trim().length > 0;
      if (!targetHasContent) {
        setAgentDraft((draft) =>
          kind === "agentDescription"
            ? { ...draft, description: result.text }
            : { ...draft, prompt: result.text },
        );
        return;
      }
      setAiPreview({
        title: kind === "agentDescription" ? "描述生成预览" : "Prompt 生成预览",
        text: result.text,
        onReplace: () => {
          setAgentDraft((draft) =>
            kind === "agentDescription"
              ? { ...draft, description: result.text }
              : { ...draft, prompt: result.text },
          );
          setAiPreview(undefined);
        },
        onAppend: () => {
          setAgentDraft((draft) =>
            kind === "agentDescription"
              ? { ...draft, description: [draft.description, result.text].filter(Boolean).join(" ") }
              : { ...draft, prompt: [draft.prompt, result.text].filter(Boolean).join("\n\n") },
          );
          setAiPreview(undefined);
        },
      });
    } finally {
      setAiAssistLoading(undefined);
    }
  };
  const toggleAgentEnabled = async (agent: AgentDefinition) => {
    const saved = await commands.saveAgent({ ...agent, enabled: !agent.enabled });
    onAgentSaved(saved);
  };
  const createMcpServer = () => {
    setMcpDraft({
      id: undefined,
      name: "",
      transport: "stdio",
      command: "",
      args: "",
      env: "",
      url: "",
      headers: "{}",
      enabled: true,
    });
    setMcpDialogOpen(true);
  };
  const editMcpServer = (server: McpServerConfig) => {
    setMcpDraft({
      id: server.id,
      name: server.name,
      transport: server.transport,
      command: server.command ?? "",
      args: (server.args ?? []).join("\n"),
      env: (server.env ?? []).join("\n"),
      url: server.url ?? "",
      headers: JSON.stringify(server.headers ?? {}, null, 2),
      enabled: server.enabled,
    });
    setMcpDialogOpen(true);
  };
  const parseMcpDraft = (): McpServerConfig | undefined => {
    let headers: Record<string, string>;
    try {
      const parsed = JSON.parse(mcpDraft.headers || "{}");
      if (!parsed || Array.isArray(parsed) || typeof parsed !== "object") return undefined;
      headers = Object.fromEntries(Object.entries(parsed).map(([key, value]) => [key, String(value)]));
    } catch {
      return undefined;
    }
    return {
      id: mcpDraft.id ?? `mcp_${crypto.randomUUID()}`,
      name: mcpDraft.name.trim(),
      transport: mcpDraft.transport,
      command: mcpDraft.command.trim(),
      args: parseCommandArgs(mcpDraft.args),
      env: mcpDraft.env.split(/\n/).map((item) => item.trim()).filter(Boolean),
      url: mcpDraft.url.trim() || undefined,
      headers,
      enabled: mcpDraft.enabled,
      status: "stopped",
      lastError: undefined,
      tools: [],
      resources: [],
      prompts: [],
    };
  };
  const mcpPayload = parseMcpDraft();
  const canSaveMcp =
    !!mcpPayload?.name &&
    ((mcpPayload.transport === "stdio" && !!mcpPayload.command) ||
      (mcpPayload.transport === "streamableHttp" && !!mcpPayload.url));
  const saveMcpServer = async () => {
    if (!mcpPayload || !canSaveMcp) return;
    const saved = await commands.saveMcpServer(mcpPayload);
    onMcpServerSaved(saved);
    setMcpDialogOpen(false);
  };
  const toggleMcpEnabled = async (server: McpServerConfig) => {
    const saved = await commands.saveMcpServer({ ...server, enabled: !server.enabled });
    onMcpServerSaved(saved);
  };

  return (
    <div className="grid h-[min(760px,calc(100vh-80px))] grid-cols-[240px_minmax(0,1fr)] bg-panel-strong text-foreground">
      <aside className="border-r bg-panel px-3 py-4">
        <div className="mb-5 px-2">
          <div className="text-base font-semibold">设置</div>
          <div className="mt-1 text-xs text-muted-foreground">应用级配置</div>
        </div>
        <nav className="space-y-1">
          {sections.map((section) => {
            const Icon = section.icon;
            return (
              <button
                key={section.id}
                onClick={() => {
                  if (systemDirty && section.id !== activeSection) {
                    setPendingSection(section.id);
                    return;
                  }
                  setActiveSection(section.id);
                }}
                className={cn(
                  "flex w-full items-center gap-2 rounded-lg px-3 py-2 text-left text-sm transition",
                  activeSection === section.id ? "bg-panel-strong shadow-sm" : "hover:bg-muted",
                )}
              >
                <Icon className="size-4 text-muted-foreground" />
                {section.label}
              </button>
            );
          })}
        </nav>
      </aside>

      <section className="min-h-0 overflow-y-auto p-7">
        {activeSection === "system" && (
          <SystemConfigPanel
            config={systemConfig}
            meta={systemConfigMeta}
            providers={providers}
            onSave={saveSystemConfig}
            onDirtyChange={(dirty) => {
              setSystemDirty(dirty);
              onSystemConfigDirtyChange(dirty);
            }}
          />
        )}

        {activeSection === "agents" && (
          <SettingsPanel title="智能体" description="管理可通过 @名称 在输入框中本轮引用的全局提示词智能体。">
            <div className="flex justify-end">
              <Button size="sm" variant="primary" onClick={createAgent}>
                <Plus className="size-4" />
                添加智能体
              </Button>
            </div>
            <div className="space-y-4">
              {agents.map((agent) => (
                <div key={agent.id} className="rounded-lg border bg-background/60 p-4">
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <div className="text-sm font-medium">{agent.name}</div>
                        <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
                          @{agent.name}
                        </span>
                        {agent.builtIn && (
                          <span className="rounded-full bg-accent/10 px-2 py-0.5 text-[11px] text-accent">内置</span>
                        )}
                        {!agent.enabled && (
                          <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">禁用</span>
                        )}
                      </div>
                      {agent.description && (
                        <div className="mt-1 text-xs text-muted-foreground">{agent.description}</div>
                      )}
                      <div className="mt-2 line-clamp-2 text-xs leading-5 text-muted-foreground">
                        {agent.prompt}
                      </div>
                    </div>
                    <div className="flex shrink-0 gap-1">
                      <Button size="sm" variant="ghost" onClick={() => editAgent(agent)}>
                        <Pencil className="size-3.5" />
                        编辑
                      </Button>
                      <Button size="sm" variant={agent.enabled ? "quiet" : "ghost"} onClick={() => void toggleAgentEnabled(agent)}>
                        <Power className="size-3.5" />
                        {agent.enabled ? "禁用" : "启用"}
                      </Button>
                      {!agent.builtIn && (
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() => void commands.deleteAgent(agent.id).then(() => onAgentDeleted(agent.id))}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      )}
                    </div>
                  </div>
                </div>
              ))}
            </div>
            <AgentDialog
              open={agentDialogOpen}
              onOpenChange={setAgentDialogOpen}
              draft={agentDraft}
              onDraftChange={setAgentDraft}
              onSave={saveAgent}
              aiDisabledReason={agentAiDisabledReason}
              titleError={agentTitleError}
              aiLoading={aiAssistLoading}
              onAiGenerate={generateAgentAssist}
            />
          </SettingsPanel>
        )}

        {activeSection === "mcp" && (
          <SettingsPanel title="工具配置" description="管理内置工具和全局启用的 MCP 服务器，工具会自动参与聊天。">
            <div className="flex justify-end">
              <Button size="sm" variant="primary" onClick={createMcpServer}>
                <Plus className="size-4" />
                添加 MCP 服务器
              </Button>
            </div>
            <div className="space-y-4">
              <BuiltInToolsCard />
              {servers.length === 0 ? (
                <div className="rounded-lg border bg-background/60 px-4 py-8 text-center text-sm text-muted-foreground">
                  还没有 MCP 服务器。
                </div>
              ) : (
                servers.map((server) => {
                  const collapsed = collapsedMcpServers[server.id] ?? false;
                  return (
                  <div key={server.id} className="rounded-lg border bg-background/60 p-4">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            className="grid size-5 shrink-0 place-items-center rounded-md text-muted-foreground transition hover:bg-muted hover:text-foreground"
                            onClick={() =>
                              setCollapsedMcpServers((prev) => ({ ...prev, [server.id]: !(prev[server.id] ?? false) }))
                            }
                            aria-label={collapsed ? "展开 MCP 服务器配置" : "折叠 MCP 服务器配置"}
                          >
                            <ChevronDown className={cn("size-3.5 transition-transform", collapsed && "-rotate-90")} />
                          </button>
                          <div className="truncate text-sm font-medium">{server.name}</div>
                          <span
                            className={cn(
                              "rounded-full px-2 py-0.5 text-[11px]",
                              server.status === "running"
                                ? "bg-accent/12 text-accent"
                                : server.status === "error"
                                  ? "bg-destructive/10 text-destructive"
                                  : "bg-muted text-muted-foreground",
                            )}
                          >
                            {mcpStatusLabel(server.status)}
                          </span>
                          <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
                            {server.transport === "stdio" ? "标准输入输出" : "HTTP"}
                          </span>
                        </div>
                        <div className="mt-1 truncate text-xs text-muted-foreground">
                          {server.transport === "stdio" ? [server.command, ...(server.args ?? [])].join(" ") : server.url}
                        </div>
                        {server.lastError && <div className="mt-2 text-xs text-destructive">{server.lastError}</div>}
                      </div>
                      <div className="flex shrink-0 flex-wrap justify-end gap-1">
                        <Button size="sm" variant="ghost" onClick={() => editMcpServer(server)}>
                          <Pencil className="size-3.5" />
                          编辑
                        </Button>
                        <Button size="sm" variant={server.enabled ? "quiet" : "ghost"} onClick={() => void toggleMcpEnabled(server)}>
                          <Power className="size-3.5" />
                          {server.enabled ? "禁用" : "启用"}
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          disabled={server.status !== "running"}
                          onClick={() => void commands.refreshMcpServer(server.id).then(onMcpServerSaved)}
                        >
                          <RefreshCw className="size-3.5" />
                          刷新
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          onClick={() =>
                            void commands.deleteMcpServer(server.id).then(() => onMcpServerDeleted(server.id))
                          }
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </div>

                    {!collapsed && (
                    <div className="mt-4 grid gap-3 md:grid-cols-3">
                      <CapabilityList
                        icon={<Wrench className="size-3.5" />}
                        title={`工具 ${server.tools?.length ?? 0}`}
                        items={(server.tools ?? []).map((tool) => ({
                          key: tool.name,
                          label: tool.title || tool.name,
                          detail: tool.description,
                        }))}
                      />
                      <CapabilityList
                        icon={<FileText className="size-3.5" />}
                        title={`资源 ${server.resources?.length ?? 0}`}
                        items={(server.resources ?? []).map((resource) => ({
                          key: resource.uri,
                          label: resource.title || resource.name,
                          detail: resource.uri,
                          action: () =>
                            void commands
                              .readMcpResource(server.id, resource.uri)
                              .then((value) => setMcpPreview({ title: resource.title || resource.name, value })),
                        }))}
                      />
                      <CapabilityList
                        icon={<MessageSquarePlus className="size-3.5" />}
                        title={`提示词 ${server.prompts?.length ?? 0}`}
                        items={(server.prompts ?? []).map((prompt) => ({
                          key: prompt.name,
                          label: prompt.title || prompt.name,
                          detail: prompt.description,
                          action: () =>
                            void commands
                              .getMcpPrompt(server.id, prompt.name, {})
                              .then((value) => setMcpPreview({ title: prompt.title || prompt.name, value })),
                        }))}
                      />
                    </div>
                    )}
                  </div>
                  );
                })
              )}
            </div>
            <McpServerDialog
              open={mcpDialogOpen}
              onOpenChange={setMcpDialogOpen}
              draft={mcpDraft}
              onDraftChange={setMcpDraft}
              canSave={canSaveMcp}
              onSave={saveMcpServer}
            />
            <PreviewDialog preview={mcpPreview} onOpenChange={(open) => !open && setMcpPreview(undefined)} />
          </SettingsPanel>
        )}

        {activeSection === "providers" && (
          <SettingsPanel title="供应商配置" description="添加 OpenAI 兼容或其他供应商，配置基础 URL、模型 ID 与 API 密钥。">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs text-muted-foreground">
                {catalogRefreshStatus ?? "可拉取模型库数据，用于默认上下文与输出上限。"}
              </div>
              <div className="flex gap-2">
                <Button size="sm" variant="ghost" disabled={catalogRefreshing} onClick={() => void refreshOpenRouterCatalog()}>
                  <RefreshCw className={cn("size-4", catalogRefreshing && "animate-spin")} />
                  {catalogRefreshing ? "更新中" : "更新模型库数据"}
                </Button>
              <Button size="sm" variant="primary" onClick={createProvider}>
                <Plus className="size-4" />
                添加供应商
              </Button>
              </div>
            </div>

            <div className="overflow-hidden rounded-lg border bg-background/60">
              {providers.length === 0 ? (
                <div className="px-4 py-8 text-center text-sm text-muted-foreground">还没有供应商，请先添加一个。</div>
              ) : (
                providers.map((provider) => (
                  <div key={provider.id} className="border-b px-4 py-3 last:border-b-0">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <div className="truncate text-sm font-medium">{provider.label}</div>
                          <span
                            className={cn(
                              "rounded-full px-2 py-0.5 text-[11px]",
                              provider.enabled ? "bg-accent/12 text-accent" : "bg-muted text-muted-foreground",
                            )}
                          >
                            {provider.enabled ? "启用中" : "已禁用"}
                          </span>
                        </div>
                        <div className="mt-1 truncate text-xs text-muted-foreground">
                          {provider.baseUrl || "默认端点"}
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        <Button size="sm" variant="ghost" onClick={() => editProvider(provider)}>
                          编辑
                        </Button>
                        <Button
                          className={cn(provider.enabled ? "border-accent/30 bg-accent/10 text-accent" : "opacity-70")}
                          size="sm"
                          variant={provider.enabled ? "quiet" : "ghost"}
                          onClick={() => void toggleProviderEnabled(provider)}
                        >
                          {provider.enabled ? "禁用" : "启用"}
                        </Button>
                      </div>
                    </div>
                    <div className="mt-3 flex flex-wrap gap-2">
                      {(provider.modelIds?.length ? provider.modelIds : [provider.defaultModel]).map((modelId) => {
                        const config = providerModelConfig(provider, modelId);
                        const enabled = config.enabled;
                        return (
                          <button
                            key={modelId}
                            className={cn(
                              "rounded-full border px-2.5 py-1 text-xs transition",
                              enabled
                                ? "border-accent/30 bg-accent/10 text-accent hover:bg-accent/15"
                                : "border-border bg-muted/45 text-muted-foreground hover:bg-muted",
                            )}
                            onClick={() => void toggleModelEnabled(provider, modelId)}
                          >
                            {modelId}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))
              )}
            </div>
            <Dialog.Root
              open={providerDialogOpen}
              onOpenChange={(open) => {
                setProviderDialogOpen(open);
                if (!open) setEditingProviderModelId(undefined);
              }}
            >
              <Dialog.Portal>
                <Dialog.Overlay className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
                <Dialog.Content className="fixed left-1/2 top-1/2 z-[61] max-h-[min(820px,calc(100vh-48px))] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
                  <div className="mb-5 flex items-start justify-between gap-4">
                    <div>
                      <Dialog.Title className="text-base font-semibold">
                        {providerDraft.id ? "编辑供应商" : "添加供应商"}
                      </Dialog.Title>
                      <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                        多个模型 ID 可用换行或英文逗号分隔。
                      </Dialog.Description>
                    </div>
                    <Dialog.Close asChild>
                      <Button className="size-8 rounded-xl" size="icon" variant="ghost">
                        <X className="size-4" />
                      </Button>
                    </Dialog.Close>
                  </div>
                  <div className="grid gap-3">
                    <div className="grid grid-cols-2 gap-3">
                      <label className="block text-xs font-medium text-muted-foreground">
                        <span className="mb-2 block">类型</span>
                        <Select
                          value={providerDraft.providerType}
                          onValueChange={(value) => setProviderDraft((draft) => ({ ...draft, providerType: value as ProviderType }))}
                          options={[
                            { label: "OpenAI", value: "openai" },
                            { label: "Anthropic", value: "anthropic" },
                            { label: "Gemini", value: "gemini" },
                            { label: "OpenRouter", value: "openrouter" },
                          ]}
                        />
                      </label>
                      <TextField
                        label="名称"
                        value={providerDraft.label}
                        placeholder="我的 OpenAI"
                        onChange={(label) => setProviderDraft((draft) => ({ ...draft, label }))}
                      />
                    </div>
                    <TextField
                      label="基础 URL"
                      value={providerDraft.baseUrl}
                      placeholder="https://api.openai.com/v1"
                      onChange={(baseUrl) => setProviderDraft((draft) => ({ ...draft, baseUrl }))}
                    />
                    <div className="grid grid-cols-2 gap-3">
                      <label className="block text-xs font-medium text-muted-foreground">
                        <span className="mb-2 block">模型 ID 列表</span>
                        <div className="min-h-[104px] rounded-lg border bg-panel-strong px-2 py-2 transition focus-within:border-accent/40">
                          <div className="flex flex-wrap gap-2">
                            {providerDraft.modelIds.map((modelId) => (
                              <span
                                key={modelId}
                                className="inline-flex max-w-full items-center gap-1.5 rounded-md border border-accent/25 bg-accent/10 px-2.5 py-1 text-xs font-medium text-accent"
                              >
                                <span className="max-w-[220px] truncate">{modelId}</span>
                                <button
                                  type="button"
                                  className="grid size-4 shrink-0 place-items-center rounded text-accent/70 transition hover:bg-accent/15 hover:text-accent"
                                  onMouseDown={(event) => {
                                    event.preventDefault();
                                    event.stopPropagation();
                                  }}
                                  onClick={(event) => {
                                    event.preventDefault();
                                    event.stopPropagation();
                                    removeProviderDraftModelId(modelId);
                                  }}
                                  aria-label={`移除 ${modelId}`}
                                >
                                  <X className="size-3" />
                                </button>
                              </span>
                            ))}
                            <input
                              value={providerModelInput}
                              placeholder={providerDraft.modelIds.length === 0 ? "输入模型 ID 后按 Enter 添加" : "继续添加..."}
                              onChange={(event) => setProviderModelInput(event.target.value)}
                              onKeyDown={(event) => {
                                if (event.key === "Enter") {
                                  event.preventDefault();
                                  addProviderDraftModelId();
                                }
                              }}
                              className="h-7 min-w-[180px] flex-1 bg-transparent px-1 text-sm text-foreground outline-none placeholder:text-muted-foreground"
                            />
                          </div>
                        </div>
                      </label>
                      <TextField
                        label="API 密钥"
                        type="password"
                        value={providerDraft.apiKey}
                        placeholder="sk-..."
                        onChange={(apiKey) => setProviderDraft((draft) => ({ ...draft, apiKey }))}
                      />
                    </div>
                    {parsedModelIds.length > 0 && (
                      <div className="space-y-2 rounded-lg border bg-background/50 p-3">
                        <div className="flex items-center justify-between gap-3">
                          <div className="text-xs font-semibold text-muted-foreground">模型参数</div>
                          <div className="text-[11px] text-muted-foreground">新增模型 ID 会按已拉取的模型库数据自动填入参数。</div>
                        </div>
                        {parsedModelIds.map((modelId) => {
                          const config = providerDraft.modelConfigs[modelId] ?? defaultProviderModelConfig(providerDraft.modelStates[modelId] ?? true);
                          const capabilitySummary = [
                            `上下文 ${config.contextLength ? formatTokenCount(config.contextLength) : "默认"}`,
                            `最大输出 ${config.maxCompletionTokens ? formatTokenCount(config.maxCompletionTokens) : "默认"}`,
                            `输出预留 ${formatTokenCount(config.reservedOutputTokens ?? 4096)}`,
                            `压缩余量 ${formatTokenCount(config.reservedCompressionTokens ?? 2048)}`,
                            `模式 ${config.thinkingEnabled ? "普通+深度思考" : "普通"}`,
                          ].join(" · ");
                          return (
                            <div key={modelId} className="flex items-center justify-between gap-3 rounded-lg border bg-panel-strong/60 px-3 py-2.5">
                              <div className="min-w-0">
                                <div className="flex items-center gap-2">
                                  <span className="truncate text-sm font-medium">{modelId}</span>
                                  <span
                                    className={cn(
                                      "shrink-0 rounded-full px-2 py-0.5 text-[11px]",
                                      config.enabled ? "bg-accent/12 text-accent" : "bg-muted text-muted-foreground",
                                    )}
                                  >
                                    {config.enabled ? "启用" : "禁用"}
                                  </span>
                                </div>
                                <div className="mt-1 truncate text-xs text-muted-foreground">{capabilitySummary}</div>
                              </div>
                              <Button size="sm" variant="ghost" onClick={() => setEditingProviderModelId(modelId)}>
                                <Pencil className="size-3.5" />
                                编辑
                              </Button>
                            </div>
                          );
                        })}
                      </div>
                    )}
                    {editingProviderModelId && (
                      <ProviderModelConfigDialog
                        open={Boolean(editingProviderModelId)}
                        modelId={editingProviderModelId}
                        config={
                          providerDraft.modelConfigs[editingProviderModelId] ??
                          defaultProviderModelConfig(providerDraft.modelStates[editingProviderModelId] ?? true)
                        }
                        onOpenChange={(open) => !open && setEditingProviderModelId(undefined)}
                        onChange={(updater) => updateProviderDraftModelConfig(editingProviderModelId, updater)}
                      />
                    )}
                    <div className="flex justify-end gap-2 pt-2">
                      <Dialog.Close asChild>
                        <Button size="sm" variant="ghost">
                          取消
                        </Button>
                      </Dialog.Close>
                      <Button size="sm" variant="primary" disabled={!canSaveProvider} onClick={saveProvider}>
                        {providerDraft.id ? "保存" : "添加"}
                      </Button>
                    </div>
                  </div>
                </Dialog.Content>
              </Dialog.Portal>
            </Dialog.Root>
          </SettingsPanel>
        )}

        {activeSection === "appearance" && (
          <SettingsPanel title="外观" description="主题切换目前在主窗口右上角，后续这里会承载更多应用偏好。">
            <div className="rounded-lg border bg-background/60 px-4 py-3 text-sm text-muted-foreground">
              当前版本仅提供主界面右上角的主题切换。
            </div>
          </SettingsPanel>
        )}

        {activeSection === "trace" && (
          <TraceBrowserPanel
            traceNodesByConversationId={traceNodesByConversationId}
          />
        )}
        <AiPreviewDialog preview={aiPreview} onOpenChange={(open) => !open && setAiPreview(undefined)} />
        <UnsavedChangesDialog
          open={!!pendingSection}
          onCancel={() => setPendingSection(undefined)}
          onDiscard={() => {
            if (pendingSection) setActiveSection(pendingSection);
            setPendingSection(undefined);
            setSystemDirty(false);
            onSystemConfigDirtyChange(false);
          }}
        />
      </section>
    </div>
  );
}

function SystemConfigPanel({
  config,
  meta,
  providers,
  onSave,
  onDirtyChange,
}: {
  config?: SystemConfig;
  meta: SystemRuntimeParamMeta[];
  providers: ProviderConfig[];
  onSave: (config: SystemConfig) => Promise<unknown>;
  onDirtyChange: (dirty: boolean) => void;
}) {
  const [draft, setDraft] = useState<SystemConfig | undefined>(config);
  const [saveDialogOpen, setSaveDialogOpen] = useState(false);
  const [saveError, setSaveError] = useState<string | undefined>();
  const [saveTitle, setSaveTitle] = useState("系统配置已保存");
  const [saveMessage, setSaveMessage] = useState("新的系统模型和运行参数已经写入本地配置。");
  const [saving, setSaving] = useState(false);
  useEffect(() => {
    setDraft(config);
  }, [config]);
  const dirty = useMemo(() => stableConfigString(draft) !== stableConfigString(config), [config, draft]);
  useEffect(() => {
    onDirtyChange(dirty);
  }, [dirty, onDirtyChange]);
  const modelOptions = providers
    .filter((provider) => provider.enabled)
    .flatMap((provider) =>
      (provider.modelIds?.length ? provider.modelIds : [provider.defaultModel])
        .filter((modelId) => providerModelConfig(provider, modelId).enabled)
        .map((modelId) => ({
          label: `${provider.label} / ${modelId}`,
          value: `${provider.id}:${modelId}`,
        })),
    );
  if (!draft) {
    return (
      <SettingsPanel title="系统配置" description="集中管理系统模型与运行时默认值。">
        <div className="rounded-lg border bg-background/60 px-4 py-8 text-center text-sm text-muted-foreground">加载中...</div>
      </SettingsPanel>
    );
  }
  const selectedModelValue = draft.systemProviderId && draft.systemModelId ? `${draft.systemProviderId}:${draft.systemModelId}` : "";
  const grouped = meta.reduce<Record<string, SystemRuntimeParamMeta[]>>((acc, item) => {
    acc[item.category] = [...(acc[item.category] ?? []), item];
    return acc;
  }, {});
  const setRuntimeParam = (key: string, value: string | number | boolean) => {
    setDraft((current) =>
      current
        ? {
            ...current,
            runtimeParams: {
              ...current.runtimeParams,
              [key]: value,
            },
          }
        : current,
    );
  };
  return (
    <SettingsPanel title="系统配置" description="系统模型仅用于 UI 辅助生成，不影响聊天会话默认模型。">
      <div className="space-y-5">
        <div className="rounded-lg border bg-background/60 p-4">
          <label className="block text-xs font-medium text-muted-foreground">
            <span className="mb-2 block">系统模型</span>
            <Select
              value={selectedModelValue}
              onValueChange={(value) => {
                const [providerId, ...modelParts] = value.split(":");
                setDraft((current) =>
                  current
                    ? {
                        ...current,
                        systemProviderId: providerId,
                        systemModelId: modelParts.join(":"),
                      }
                    : current,
                );
              }}
              options={modelOptions.length ? modelOptions : [{ label: "没有可用的已启用模型", value: "" }]}
            />
          </label>
        </div>
        {Object.entries(grouped).map(([category, items]) => (
          <div key={category} className="rounded-lg border bg-background/60 p-4">
            <div className="mb-3 text-sm font-semibold">{category}</div>
            <div className="grid gap-3 md:grid-cols-2">
              {items.map((item) => {
                const value = draft.runtimeParams[item.key] ?? item.defaultValue;
                return (
                  <label key={item.key} className="block text-xs font-medium text-muted-foreground">
                    <span className="mb-1.5 block">{item.label}</span>
                    {item.valueType === "boolean" ? (
                      <input
                        type="checkbox"
                        checked={Boolean(value)}
                        onChange={(event) => setRuntimeParam(item.key, event.target.checked)}
                        className="accent-[hsl(var(--accent))]"
                      />
                    ) : item.valueType === "enum" ? (
                      <Select
                        value={String(value)}
                        onValueChange={(next) => setRuntimeParam(item.key, next)}
                        options={(item.options ?? []).map((option) => ({ label: option, value: option }))}
                      />
                    ) : (
                      <input
                        type={item.valueType === "number" ? "number" : "text"}
                        min={item.min}
                        max={item.max}
                        value={String(value)}
                        onChange={(event) =>
                          setRuntimeParam(
                            item.key,
                            item.valueType === "number" ? Number(event.target.value) : event.target.value,
                          )
                        }
                        className="h-9 w-full rounded-lg border bg-panel-strong px-3 text-sm text-foreground outline-none transition focus:border-accent/40"
                      />
                    )}
                    <span className="mt-1 block text-[11px] font-normal leading-5 text-muted-foreground/80">{item.description}</span>
                  </label>
                );
              })}
            </div>
          </div>
        ))}
        <div className="flex justify-end">
          <Button
            size="sm"
            variant="primary"
            disabled={saving}
            onClick={async () => {
              if (!dirty) {
                setSaveError(undefined);
                setSaveTitle("没有未保存修改");
                setSaveMessage("当前没有未保存的系统配置修改。");
                setSaveDialogOpen(true);
                return;
              }
              setSaving(true);
              setSaveError(undefined);
              try {
                const saved = await onSave(draft);
                if (saved && typeof saved === "object") {
                  setDraft(saved as SystemConfig);
                }
                setSaveTitle("系统配置已保存");
                setSaveMessage("新的系统模型和运行参数已经写入本地配置。");
                setSaveDialogOpen(true);
              } catch (error) {
                setSaveError(error instanceof Error ? error.message : String(error));
                setSaveTitle("保存失败");
                setSaveDialogOpen(true);
              } finally {
                setSaving(false);
              }
            }}
          >
            {saving ? "保存中..." : "保存系统配置"}
          </Button>
        </div>
        <Dialog.Root open={saveDialogOpen} onOpenChange={setSaveDialogOpen}>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
            <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(460px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
              <Dialog.Title className="text-base font-semibold">
                {saveTitle}
              </Dialog.Title>
              <Dialog.Description className="mt-2 text-sm leading-6 text-muted-foreground">
                {saveError ?? saveMessage}
              </Dialog.Description>
              <div className="mt-4 flex justify-end">
                <Button size="sm" variant="primary" onClick={() => setSaveDialogOpen(false)}>
                  知道了
                </Button>
              </div>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      </div>
    </SettingsPanel>
  );
}

function BuiltInToolsCard() {
  return (
    <div className="space-y-4">
      {BUILTIN_TOOL_ITEMS.map((tool) => (
        <div key={tool.key} className="rounded-lg border border-accent/20 bg-background/60 p-4">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <Wrench className="size-3.5 shrink-0 text-muted-foreground" />
                <div className="truncate text-sm font-medium">{tool.label}</div>
                <Tooltip.Provider delayDuration={180}>
                  <Tooltip.Root>
                    <Tooltip.Trigger asChild>
                      <span className="cursor-help rounded-full bg-accent/10 px-2 py-0.5 text-[11px] text-accent">
                        内置工具
                      </span>
                    </Tooltip.Trigger>
                    <Tooltip.Portal>
                      <Tooltip.Content
                        side="top"
                        sideOffset={8}
                        className="z-[90] max-w-[420px] whitespace-nowrap rounded-lg border border-border/70 bg-panel-strong px-3 py-2 text-xs leading-5 text-foreground shadow-xl data-[state=delayed-open]:animate-in data-[state=delayed-open]:fade-in-0 data-[state=delayed-open]:zoom-in-95"
                      >
                        {BUILTIN_TOOL_TOOLTIP}
                        <Tooltip.Arrow className="fill-panel-strong" />
                      </Tooltip.Content>
                    </Tooltip.Portal>
                  </Tooltip.Root>
                </Tooltip.Provider>
              </div>
              <div className="mt-1 pl-5 text-xs leading-5 text-muted-foreground">{tool.detail}</div>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

function DocumentLibrarySettings({ embedded = false, focus }: { embedded?: boolean; focus?: DocumentLibraryFocus }) {
  const theme = useAppStore((state) => state.theme);
  const [selectedCollectionId, setSelectedCollectionId] = useState<string | undefined>();
  const [selectedDocumentId, setSelectedDocumentId] = useState<string | undefined>();
  const [modalMode, setModalMode] = useState<"collection" | "document" | "import" | undefined>();
  const [collectionDraft, setCollectionDraft] = useState({ name: "", description: "" });
  const [documentDraft, setDocumentDraft] = useState({
    id: undefined as string | undefined,
    title: "",
    content: "",
    summary: "",
    importPath: "",
  });
  const [pendingDeleteDocument, setPendingDeleteDocument] = useState<LibraryDocument | undefined>();
  const collectionsQuery = useQuery({
    queryKey: ["document-collections"],
    queryFn: () => commands.listDocumentCollections(),
  });
  const collections = collectionsQuery.data ?? [];
  const selectedCollection = selectedCollectionId
    ? collections.find((collection) => collection.id === selectedCollectionId)
    : undefined;
  const selectedCollectionForWrite = selectedCollection ?? collections[0];
  useEffect(() => {
    if (!focus) return;
    if (focus.collectionId) setSelectedCollectionId(focus.collectionId);
    if (focus.documentId) setSelectedDocumentId(focus.documentId);
    if (focus.collectionId && !focus.documentId) setSelectedDocumentId(undefined);
  }, [focus?.focusKey]);
  const documentsQuery = useQuery({
    queryKey: ["documents", selectedCollectionForWrite?.id],
    enabled: Boolean(selectedCollectionForWrite?.id),
    queryFn: () => commands.listDocuments(selectedCollectionForWrite!.id),
  });
  const documents = documentsQuery.data ?? [];
  const documentQueries = useQueries({
    queries: collections.map((collection) => ({
      queryKey: ["documents", collection.id],
      queryFn: () => commands.listDocuments(collection.id),
    })),
  });
  const documentsByCollectionId = useMemo(() => {
    const next = new Map<string, LibraryDocument[]>();
    collections.forEach((collection, index) => {
      next.set(collection.id, documentQueries[index]?.data ?? []);
    });
    return next;
  }, [collections, documentQueries]);
  const selectedDocument = selectedDocumentId
    ? documents.find((document) => document.id === selectedDocumentId)
    : undefined;
  useEffect(() => {
    if (selectedDocumentId && documents.length > 0 && !documents.some((document) => document.id === selectedDocumentId)) {
      setSelectedDocumentId(undefined);
    }
  }, [documents, selectedDocumentId]);
  const refresh = async () => {
    await collectionsQuery.refetch();
    await Promise.all([documentsQuery.refetch(), ...documentQueries.map((query) => query.refetch())]);
  };
  const startNewCollection = () => {
    setCollectionDraft({ name: "", description: "" });
    setModalMode("collection");
  };
  const startNewDocument = () => {
    if (!selectedCollectionId && selectedCollectionForWrite) setSelectedCollectionId(selectedCollectionForWrite.id);
    clearDocumentDraft();
    setModalMode("document");
  };
  const startImportDocument = () => {
    if (!selectedCollectionId && selectedCollectionForWrite) setSelectedCollectionId(selectedCollectionForWrite.id);
    clearDocumentDraft();
    setModalMode("import");
  };
  const saveCollection = async () => {
    if (!collectionDraft.name.trim()) return;
    const saved = await commands.saveDocumentCollection({
      name: collectionDraft.name.trim(),
      description: collectionDraft.description.trim() || undefined,
    });
    setCollectionDraft({ name: "", description: "" });
    setSelectedCollectionId(saved.id);
    setModalMode(undefined);
    await refresh();
  };
  const editDocument = (document: LibraryDocument) => {
    setDocumentDraft({
      id: document.id,
      title: document.title,
      content: document.content,
      summary: document.summary ?? "",
      importPath: "",
    });
    setModalMode("document");
  };
  const clearDocumentDraft = () => setDocumentDraft({ id: undefined, title: "", content: "", summary: "", importPath: "" });
  const saveDocument = async () => {
    if (!selectedCollectionForWrite || !documentDraft.title.trim() || !documentDraft.content.trim()) return;
    const saved = await commands.saveDocument({
      id: documentDraft.id,
      collectionId: selectedCollectionForWrite.id,
      title: documentDraft.title.trim(),
      content: documentDraft.content,
      summary: documentDraft.summary.trim() || undefined,
    });
    setSelectedDocumentId(saved.id);
    clearDocumentDraft();
    setModalMode(undefined);
    await refresh();
  };
  const importDocument = async () => {
    if (!selectedCollectionForWrite || !documentDraft.importPath.trim()) return;
    const imported = await commands.importDocument({
      collectionId: selectedCollectionForWrite.id,
      path: documentDraft.importPath.trim(),
      title: documentDraft.title.trim() || undefined,
      summary: documentDraft.summary.trim() || undefined,
    });
    setSelectedDocumentId(imported.id);
    clearDocumentDraft();
    setModalMode(undefined);
    await refresh();
  };
  const deleteDocument = async () => {
    if (!pendingDeleteDocument) return;
    await commands.deleteDocument(pendingDeleteDocument.id);
    setPendingDeleteDocument(undefined);
    setSelectedDocumentId(undefined);
    await documentsQuery.refetch();
  };
  const documentTreeData = useMemo<AppTreeNode[]>(
    () =>
      collections.map((collection) => {
        const collectionDocuments = documentsByCollectionId.get(collection.id) ?? [];
        return {
          id: `collection:${collection.id}`,
          label: collection.name,
          meta: `${collectionDocuments.length} docs`,
          status: "done",
          onSelect: () => {
            setSelectedCollectionId(collection.id);
            setSelectedDocumentId(undefined);
          },
          children: collectionDocuments.map((document) => ({
            id: `document:${document.id}`,
            label: document.title,
            meta: "document",
            status: "done",
            onSelect: () => setSelectedDocumentId(document.id),
          })),
        };
      }),
    [collections, documentsByCollectionId],
  );

  const content = (
      <div className={cn("flex min-h-0 flex-col overflow-hidden", embedded ? "h-full" : "h-[min(620px,calc(100vh-210px))] min-h-[480px]")}>
        <div className="flex shrink-0 justify-end gap-2 pb-4">
            <Button size="sm" variant="ghost" onClick={startNewCollection}>
              <Plus className="size-4" />
              新建合集
            </Button>
            <Button size="sm" variant="ghost" disabled={!selectedCollectionForWrite} onClick={startImportDocument}>
              <FileText className="size-4" />
              导入文档
            </Button>
            <Button size="sm" variant="primary" disabled={!selectedCollectionForWrite} onClick={startNewDocument}>
              <Plus className="size-4" />
              新建文档
            </Button>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-[300px_minmax(0,1fr)] gap-4">
          <aside className="flex min-h-0 flex-col overflow-hidden rounded-xl border bg-background/55 p-3">
            <div className="mb-3 flex items-center justify-between gap-2 px-1">
              <div className="truncate text-sm font-semibold">目录</div>
              <div className="shrink-0 text-[11px] text-muted-foreground">
                {collections.length} 个合集 · {documents.length} 篇文档
              </div>
            </div>
            {collections.length === 0 ? (
              <div className="rounded-lg border border-dashed bg-muted/20 px-3 py-4 text-sm text-muted-foreground">
                还没有文档合集。
              </div>
            ) : (
              <AppFileTree
                data={documentTreeData}
                height="100%"
                className="min-h-0 flex-1"
                selection={selectedDocument ? `document:${selectedDocument.id}` : selectedCollection ? `collection:${selectedCollection.id}` : undefined}
              />
            )}
          </aside>

          <section className="min-h-0 overflow-y-auto rounded-xl border bg-background/55 p-5">
            {selectedDocument ? (
              <div className="mx-auto max-w-3xl">
                <div className="mb-4 flex items-start justify-between gap-3 border-b pb-3">
                  <div className="min-w-0">
                    <h3 className="truncate text-xl font-semibold">{selectedDocument.title}</h3>
                    {selectedDocument.summary && (
                      <p className="mt-2 text-sm leading-6 text-muted-foreground">{selectedDocument.summary}</p>
                    )}
                  </div>
                  <div className="flex shrink-0 gap-2">
                    <Button size="sm" variant="ghost" onClick={() => editDocument(selectedDocument)}>
                      编辑
                    </Button>
                    <Button size="sm" variant="ghost" onClick={() => setPendingDeleteDocument(selectedDocument)}>
                      <Trash2 className="size-3.5" />
                    </Button>
                  </div>
                </div>
                <div className="markdown-body">
                  <XMarkdown
                    className={cn(theme === "dark" ? "x-markdown-dark" : "x-markdown-light")}
                    content={selectedDocument.content}
                  />
                </div>
              </div>
            ) : (
              <div className="grid h-full place-items-center rounded-xl border border-dashed bg-muted/15 text-sm text-muted-foreground">
                选择左侧文档，或通过上方按钮新建/导入。
              </div>
            )}
          </section>
        </div>

        <Dialog.Root open={modalMode === "collection"} onOpenChange={(open) => !open && setModalMode(undefined)}>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
            <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(520px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
              <Dialog.Title className="text-base font-semibold">新建合集</Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">合集用于组织一组相关文档。</Dialog.Description>
              <div className="mt-4 grid gap-3">
                <input
                  value={collectionDraft.name}
                  onChange={(event) => setCollectionDraft((draft) => ({ ...draft, name: event.target.value }))}
                  placeholder="合集名称"
                  className="w-full rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                />
                <textarea
                  value={collectionDraft.description}
                  onChange={(event) => setCollectionDraft((draft) => ({ ...draft, description: event.target.value }))}
                  placeholder="描述"
                  rows={3}
                  className="w-full resize-none rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                />
                <div className="flex justify-end gap-2">
                  <Button size="sm" variant="ghost" onClick={() => setModalMode(undefined)}>
                    取消
                  </Button>
                  <Button size="sm" variant="primary" disabled={!collectionDraft.name.trim()} onClick={() => void saveCollection()}>
                    创建合集
                  </Button>
                </div>
              </div>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>

        <Dialog.Root open={modalMode === "document" || modalMode === "import"} onOpenChange={(open) => !open && setModalMode(undefined)}>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
            <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
              <Dialog.Title className="text-base font-semibold">
                {modalMode === "import" ? "导入文档" : documentDraft.id ? "编辑文档" : "新建文档"}
              </Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                {modalMode === "import" ? "支持 .txt/.md/.markdown 本地路径。" : "正文使用 Markdown 保存。"}
              </Dialog.Description>
              <div className="mt-4 grid gap-3">
                <input
                  value={documentDraft.title}
                  onChange={(event) => setDocumentDraft((draft) => ({ ...draft, title: event.target.value }))}
                  placeholder="文档标题"
                  className="w-full rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                />
                {modalMode === "import" && (
                  <input
                    value={documentDraft.importPath}
                    onChange={(event) => setDocumentDraft((draft) => ({ ...draft, importPath: event.target.value }))}
                    placeholder="/path/to/document.md"
                    className="w-full rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                  />
                )}
                <textarea
                  value={documentDraft.summary}
                  onChange={(event) => setDocumentDraft((draft) => ({ ...draft, summary: event.target.value }))}
                  placeholder="摘要，可留空自动生成"
                  rows={2}
                  className="w-full resize-none rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                />
                {modalMode === "document" && (
                  <textarea
                    value={documentDraft.content}
                    onChange={(event) => setDocumentDraft((draft) => ({ ...draft, content: event.target.value }))}
                    placeholder="Markdown 正文"
                    rows={12}
                    className="max-h-[44vh] w-full resize-y rounded-lg border bg-panel-strong px-3 py-2 text-sm outline-none focus:border-accent/40"
                  />
                )}
                <div className="flex justify-end gap-2">
                  <Button size="sm" variant="ghost" onClick={() => setModalMode(undefined)}>
                    取消
                  </Button>
                  {modalMode === "import" ? (
                    <Button size="sm" variant="primary" disabled={!selectedCollectionForWrite || !documentDraft.importPath.trim()} onClick={() => void importDocument()}>
                      导入
                    </Button>
                  ) : (
                    <Button size="sm" variant="primary" disabled={!selectedCollectionForWrite || !documentDraft.title.trim() || !documentDraft.content.trim()} onClick={() => void saveDocument()}>
                      保存
                    </Button>
                  )}
                </div>
              </div>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>

        <Dialog.Root open={!!pendingDeleteDocument} onOpenChange={(open) => !open && setPendingDeleteDocument(undefined)}>
          <Dialog.Portal>
            <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
            <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(520px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
              <Dialog.Title className="text-base font-semibold">需要确认选项</Dialog.Title>
              <Dialog.Description className="mt-2 text-sm text-muted-foreground">
                确认删除文档「{pendingDeleteDocument?.title}」？此操作不可撤销。
              </Dialog.Description>
              <div className="mt-4 flex justify-end gap-2">
                <Button size="sm" variant="ghost" onClick={() => setPendingDeleteDocument(undefined)}>
                  取消
                </Button>
                <Button size="sm" variant="primary" onClick={() => void deleteDocument()}>
                  删除
                </Button>
              </div>
            </Dialog.Content>
          </Dialog.Portal>
        </Dialog.Root>
      </div>
  );

  if (embedded) {
    return content;
  }

  return (
    <SettingsPanel title="文档库" description="管理可供 LLM 检索、读取和维护的本地知识文档。">
      {content}
    </SettingsPanel>
  );
}

function CapabilityList({
  icon,
  title,
  items,
}: {
  icon: React.ReactNode;
  title: string;
  items: Array<{ key: string; label: string; detail?: string; action?: () => void }>;
}) {
  return (
    <div className="rounded-lg bg-muted/35 p-3">
      <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.14em] text-muted-foreground">
        {icon}
        {title}
      </div>
      <div className="space-y-1">
        {items.length === 0 ? (
          <div className="text-xs text-muted-foreground">暂无</div>
        ) : (
          items.slice(0, 8).map((item) => (
            <button
              key={item.key}
              className="block w-full rounded-md px-2 py-1.5 text-left transition hover:bg-background/70"
              onClick={item.action}
              disabled={!item.action}
            >
              <div className="truncate text-xs font-medium">{item.label}</div>
              {item.detail && <div className="truncate text-[11px] text-muted-foreground">{item.detail}</div>}
            </button>
          ))
        )}
      </div>
    </div>
  );
}

function ProviderModelConfigDialog({
  open,
  modelId,
  config,
  onOpenChange,
  onChange,
}: {
  open: boolean;
  modelId: string;
  config: ProviderModelConfig;
  onOpenChange: (open: boolean) => void;
  onChange: (updater: (config: ProviderModelConfig) => ProviderModelConfig) => void;
}) {
  const setNumber = (
    key: "contextLength" | "maxCompletionTokens" | "reservedOutputTokens" | "reservedCompressionTokens",
    raw: string,
  ) => {
    onChange((current) => ({
      ...current,
      [key]: raw.trim()
        ? Number(raw)
        : key === "reservedOutputTokens"
          ? 4096
          : key === "reservedCompressionTokens"
            ? 2048
            : undefined,
    }));
  };
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] max-h-[min(760px,calc(100vh-48px))] w-[min(720px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 overflow-y-auto rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
          <div className="mb-5 flex items-start justify-between gap-4">
            <div className="min-w-0">
              <Dialog.Title className="truncate text-base font-semibold">{modelId}</Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                编辑该模型的上下文、输出预算与运行参数。
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <Button className="size-8 rounded-xl" size="icon" variant="ghost">
                <X className="size-4" />
              </Button>
            </Dialog.Close>
          </div>
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-4 rounded-lg border bg-background/35 p-3 text-sm">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.enabled}
                  onChange={(event) => onChange((current) => ({ ...current, enabled: event.target.checked }))}
                  className="accent-[hsl(var(--accent))]"
                />
                启用
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.normalEnabled ?? true}
                  onChange={(event) =>
                    onChange((current) => ({
                      ...current,
                      normalEnabled: event.target.checked,
                      defaultMode: event.target.checked ? "normal" : current.thinkingEnabled ? "thinking" : "normal",
                    }))
                  }
                  className="accent-[hsl(var(--accent))]"
                />
                普通模式
              </label>
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={config.thinkingEnabled ?? false}
                  onChange={(event) =>
                    onChange((current) => ({
                      ...current,
                      thinkingEnabled: event.target.checked,
                      defaultMode: event.target.checked && !current.normalEnabled ? "thinking" : "normal",
                    }))
                  }
                  className="accent-[hsl(var(--accent))]"
                />
                深度思考
              </label>
            </div>

            <div className="rounded-lg border bg-background/35 p-3">
              <div className="grid gap-2 md:grid-cols-2">
                <TextField
                  label="上下文窗口"
                  type="number"
                  value={config.contextLength?.toString() ?? ""}
                  placeholder="默认"
                  onChange={(value) => setNumber("contextLength", value)}
                />
                <TextField
                  label="最大输出"
                  type="number"
                  value={config.maxCompletionTokens?.toString() ?? ""}
                  placeholder="默认"
                  onChange={(value) => setNumber("maxCompletionTokens", value)}
                />
                <TextField
                  label="预留输出预算"
                  type="number"
                  value={(config.reservedOutputTokens ?? 4096).toString()}
                  onChange={(value) => setNumber("reservedOutputTokens", value)}
                />
                <TextField
                  label="压缩安全余量"
                  type="number"
                  value={(config.reservedCompressionTokens ?? 2048).toString()}
                  onChange={(value) => setNumber("reservedCompressionTokens", value)}
                />
              </div>
            </div>

            <div className="grid gap-3 md:grid-cols-2">
              <ModelParamsEditor
                title="普通"
                params={config.normal}
                onChange={(normal) => onChange((current) => ({ ...current, normal }))}
              />
              <ModelParamsEditor
                title="深度思考"
                params={config.thinking}
                onChange={(thinking) => onChange((current) => ({ ...current, thinking }))}
              />
            </div>
            <div className="flex justify-end">
              <Dialog.Close asChild>
                <Button size="sm" variant="primary">
                  完成
                </Button>
              </Dialog.Close>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function ModelParamsEditor({
  title,
  params,
  onChange,
}: {
  title: string;
  params: ProviderModelParams;
  onChange: (params: ProviderModelParams) => void;
}) {
  const setNumber = (key: keyof ProviderModelParams, raw: string) => {
    onChange({ ...params, [key]: raw.trim() === "" ? undefined : Number(raw) });
  };
  return (
    <div className="rounded-lg border bg-background/45 p-3">
      <div className="mb-3 text-xs font-semibold text-muted-foreground">{title}</div>
      <div className="grid gap-2">
        <TextField
          label="temperature"
          type="number"
          value={params.temperature?.toString() ?? ""}
          placeholder="默认"
          onChange={(value) => setNumber("temperature", value)}
        />
        <TextField
          label="topP"
          type="number"
          value={params.topP?.toString() ?? ""}
          placeholder="默认"
          onChange={(value) => setNumber("topP", value)}
        />
        <TextField
          label="maxTokens"
          type="number"
          value={params.maxTokens?.toString() ?? ""}
          placeholder="默认"
          onChange={(value) => setNumber("maxTokens", value)}
        />
        <label className="flex items-center gap-2 text-xs text-muted-foreground">
          <input
            type="checkbox"
            checked={params.disableThinking ?? false}
            onChange={(event) => onChange({ ...params, disableThinking: event.target.checked })}
            className="accent-[hsl(var(--accent))]"
          />
          禁用 thinking 参数
        </label>
      </div>
    </div>
  );
}

function AssistFieldHeader({
  label,
  disabledReason,
  loading,
  onClick,
}: {
  label: string;
  disabledReason?: string;
  loading?: boolean;
  onClick: () => void;
}) {
  const button = (
    <Button size="sm" variant="ghost" disabled={!!disabledReason || loading} onClick={onClick}>
      <Sparkles className="size-3.5" />
      {loading ? "生成中" : "AI"}
    </Button>
  );
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {disabledReason ? (
        <Tooltip.Provider delayDuration={180}>
          <Tooltip.Root>
            <Tooltip.Trigger asChild>{button}</Tooltip.Trigger>
            <Tooltip.Portal>
              <Tooltip.Content className="z-[90] rounded-lg border bg-panel-strong px-3 py-2 text-xs shadow-xl" side="top">
                {disabledReason}
                <Tooltip.Arrow className="fill-panel-strong" />
              </Tooltip.Content>
            </Tooltip.Portal>
          </Tooltip.Root>
        </Tooltip.Provider>
      ) : (
        button
      )}
    </div>
  );
}

function AgentDialog({
  open,
  onOpenChange,
  draft,
  onDraftChange,
  onSave,
  aiDisabledReason,
  titleError,
  aiLoading,
  onAiGenerate,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  draft: AgentDefinition;
  onDraftChange: React.Dispatch<React.SetStateAction<AgentDefinition>>;
  onSave: () => void;
  aiDisabledReason?: string;
  titleError?: string;
  aiLoading?: string;
  onAiGenerate: (kind: AiAssistGeneratePayload["kind"]) => void;
}) {
  const canSave = draft.name.trim().length > 0 && draft.prompt.trim().length > 0 && !titleError;
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[61] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
          <div className="mb-5 flex items-start justify-between gap-4">
            <div>
              <Dialog.Title className="text-base font-semibold">{draft.builtIn ? "编辑内置智能体" : "编辑智能体"}</Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                输入框中使用 @{draft.name || "名称"} 可让该智能体在本轮生效。
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <Button className="size-8 rounded-xl" size="icon" variant="ghost">
                <X className="size-4" />
              </Button>
            </Dialog.Close>
          </div>
          <div className="grid gap-3">
            <TextField
              label="标题"
              value={draft.name}
              placeholder="研究员"
              onChange={(name) => onDraftChange((item) => ({ ...item, name }))}
            />
            {titleError && (
              <div className="rounded-lg border border-destructive/25 bg-destructive/10 px-3 py-2 text-xs text-destructive">
                {titleError}
              </div>
            )}
            <AssistFieldHeader
              label="描述"
              disabledReason={aiDisabledReason}
              loading={aiLoading === "agentDescription"}
              onClick={() => onAiGenerate("agentDescription")}
            />
            <input
              value={draft.description ?? ""}
              placeholder="这个智能体适合处理什么任务"
              onChange={(event) => onDraftChange((item) => ({ ...item, description: event.target.value }))}
              className="h-9 w-full rounded-lg border bg-panel-strong px-3 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
            />
            <AssistFieldHeader
              label="Prompt"
              disabledReason={aiDisabledReason}
              loading={aiLoading === "agentPrompt"}
              onClick={() => onAiGenerate("agentPrompt")}
            />
            <textarea
              value={draft.prompt}
              placeholder="定义智能体的角色、边界和输出风格"
              onChange={(event) => onDraftChange((item) => ({ ...item, prompt: event.target.value }))}
              rows={12}
              className="min-h-[260px] w-full resize-y rounded-lg border bg-panel-strong px-3 py-2 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
            />
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={draft.enabled}
                onChange={(event) => onDraftChange((item) => ({ ...item, enabled: event.target.checked }))}
                className="accent-[hsl(var(--accent))]"
              />
              启用后可在输入框通过 @ 引用
            </label>
            <div className="flex justify-end gap-2 pt-2">
              <Dialog.Close asChild>
                <Button size="sm" variant="ghost">
                  取消
                </Button>
              </Dialog.Close>
              <Button size="sm" variant="primary" disabled={!canSave} onClick={onSave}>
                保存
              </Button>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function McpServerDialog({
  open,
  onOpenChange,
  draft,
  onDraftChange,
  canSave,
  onSave,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  draft: {
    id: string | undefined;
    name: string;
    transport: McpServerConfig["transport"];
    command: string;
    args: string;
    env: string;
    url: string;
    headers: string;
    enabled: boolean;
  };
  onDraftChange: React.Dispatch<React.SetStateAction<typeof draft>>;
  canSave: boolean;
  onSave: () => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[61] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
          <div className="mb-5 flex items-start justify-between gap-4">
            <div>
              <Dialog.Title className="text-base font-semibold">{draft.id ? "编辑 MCP 服务器" : "添加 MCP 服务器"}</Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                支持标准输入输出与流式 HTTP；请求头必须是 JSON 对象。
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <Button className="size-8 rounded-xl" size="icon" variant="ghost">
                <X className="size-4" />
              </Button>
            </Dialog.Close>
          </div>
          <div className="grid gap-3">
            <div className="grid grid-cols-2 gap-3">
              <TextField
                label="名称"
                value={draft.name}
                placeholder="文件系统"
                onChange={(name) => onDraftChange((item) => ({ ...item, name }))}
              />
              <label className="block text-xs font-medium text-muted-foreground">
                <span className="mb-2 block">传输方式</span>
                <Select
                  value={draft.transport}
                  onValueChange={(transport) =>
                    onDraftChange((item) => ({ ...item, transport: transport as McpServerConfig["transport"] }))
                  }
                  options={[
                    { label: "标准输入输出", value: "stdio" },
                    { label: "流式 HTTP", value: "streamableHttp" },
                  ]}
                />
              </label>
            </div>

            {draft.transport === "stdio" ? (
              <>
                <TextField
                  label="命令"
                  value={draft.command}
                  placeholder="npx"
                  onChange={(command) => onDraftChange((item) => ({ ...item, command }))}
                />
                <TextareaField
                  label="参数"
                  value={draft.args}
                  placeholder={"-y @modelcontextprotocol/server-filesystem /Users/fwgood/WebstormProjects/tinya"}
                  onChange={(args) => onDraftChange((item) => ({ ...item, args }))}
                />
                <TextareaField
                  label="环境变量"
                  value={draft.env}
                  placeholder="KEY=value"
                  onChange={(env) => onDraftChange((item) => ({ ...item, env }))}
                />
              </>
            ) : (
              <>
                <TextField
                  label="地址 URL"
                  value={draft.url}
                  placeholder="http://127.0.0.1:3000/mcp"
                  onChange={(url) => onDraftChange((item) => ({ ...item, url }))}
                />
                <TextareaField
                  label="请求头 JSON"
                  value={draft.headers}
                  placeholder={'{\n  "Authorization": "Bearer ..."\n}'}
                  onChange={(headers) => onDraftChange((item) => ({ ...item, headers }))}
                />
              </>
            )}
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={draft.enabled}
                onChange={(event) => onDraftChange((item) => ({ ...item, enabled: event.target.checked }))}
                className="accent-[hsl(var(--accent))]"
              />
              启用后自动启动，并参与聊天工具列表
            </label>
            <div className="flex justify-end gap-2 pt-2">
              <Dialog.Close asChild>
                <Button size="sm" variant="ghost">
                  取消
                </Button>
              </Dialog.Close>
              <Button size="sm" variant="primary" disabled={!canSave} onClick={onSave}>
                保存
              </Button>
            </div>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function PreviewDialog({
  preview,
  onOpenChange,
}: {
  preview?: { title: string; value: unknown };
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog.Root open={!!preview} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
          <Dialog.Title className="text-base font-semibold">{preview?.title}</Dialog.Title>
          <pre className="mt-4 max-h-[520px] overflow-auto rounded-lg bg-muted/50 p-3 text-xs">
            {JSON.stringify(preview?.value, null, 2)}
          </pre>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function AiPreviewDialog({
  preview,
  onOpenChange,
}: {
  preview?: AiPreviewState;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog.Root open={!!preview} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[70] bg-black/35 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[71] w-[min(760px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
          <Dialog.Title className="text-base font-semibold">{preview?.title}</Dialog.Title>
          <div className="mt-4 max-h-[460px] overflow-auto whitespace-pre-wrap rounded-lg border bg-background/55 p-3 text-sm leading-6">
            {preview?.text}
          </div>
          <div className="mt-4 flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => onOpenChange(false)}>
              取消
            </Button>
            {preview?.onAppend && (
              <Button size="sm" variant="ghost" onClick={preview.onAppend}>
                追加
              </Button>
            )}
            <Button size="sm" variant="primary" onClick={preview?.onReplace}>
              替换
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function stableConfigString(value: unknown): string {
  if (value === undefined) return "";
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableConfigString).join(",")}]`;
  const record = value as Record<string, unknown>;
  return `{${Object.keys(record)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${stableConfigString(record[key])}`)
    .join(",")}}`;
}

function UnsavedChangesDialog({
  open,
  onCancel,
  onDiscard,
}: {
  open: boolean;
  onCancel: () => void;
  onDiscard: () => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={(nextOpen) => !nextOpen && onCancel()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[80] bg-black/35 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[81] w-[min(480px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
          <Dialog.Title className="text-base font-semibold">有未保存的系统配置</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm leading-6 text-muted-foreground">
            当前系统配置的修改还没有保存。离开后这些修改会被丢弃。
          </Dialog.Description>
          <div className="mt-4 flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={onCancel}>
              继续编辑
            </Button>
            <Button size="sm" variant="primary" onClick={onDiscard}>
              丢弃修改
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function ToolApprovalConfirmationBar({
  approval,
  onRespond,
}: {
  approval?: McpToolApprovalEvent;
  onRespond: (approved: boolean) => void | Promise<void>;
}) {
  const [submitting, setSubmitting] = useState(false);
  useEffect(() => {
    setSubmitting(false);
  }, [approval?.approvalId]);
  if (!approval) return null;
  const respond = async (approved: boolean) => {
    if (submitting) return;
    setSubmitting(true);
    try {
      await onRespond(approved);
    } finally {
      setSubmitting(false);
    }
  };
  return (
    <div className="rounded-xl border border-accent/30 bg-accent/[0.06] p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="text-sm font-semibold">需要确认工具调用</div>
          <div className="mt-1 truncate text-sm text-muted-foreground">
            {approval.serverName} / {approval.toolName}
          </div>
        </div>
        <Wrench className="size-4 shrink-0 text-accent" />
      </div>
      <div className="mt-3 rounded-lg bg-background/45 px-3 py-2 text-xs leading-5 text-muted-foreground">
        {approval.reason}
      </div>
      <pre className="mt-2 max-h-28 overflow-auto rounded-lg bg-background/60 p-2 text-[11px] text-muted-foreground">
        {JSON.stringify(approval.arguments ?? {}, null, 2)}
      </pre>
      <div className="mt-3 flex justify-end gap-2">
        <Button size="sm" variant="ghost" disabled={submitting} onClick={() => void respond(false)}>
          拒绝
        </Button>
        <Button size="sm" variant="primary" disabled={submitting} onClick={() => void respond(true)}>
          允许
        </Button>
      </div>
    </div>
  );
}

function OptionConfirmationBar({
  confirmation,
  onRespond,
}: {
  confirmation?: OptionConfirmationEvent;
  onRespond: (payload: {
    confirmationId: string;
    selectedOptionId?: string;
    customValue?: string;
    cancelled: boolean;
  }) => void | Promise<void>;
}) {
  const [selectedOptionId, setSelectedOptionId] = useState<string | undefined>();
  const [customValue, setCustomValue] = useState("");
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    setSelectedOptionId(undefined);
    setCustomValue("");
    setSubmitting(false);
  }, [confirmation?.confirmationId]);

  if (!confirmation) return null;

  const custom = customValue.trim();
  const canSubmit = Boolean(selectedOptionId || custom);
  const submit = async (cancelled: boolean) => {
    if (submitting) return;
    if (!cancelled && !canSubmit) return;
    setSubmitting(true);
    try {
      await onRespond({
        confirmationId: confirmation.confirmationId,
        selectedOptionId: custom ? undefined : selectedOptionId,
        customValue: custom || undefined,
        cancelled,
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mb-2 border-b border-border/45 px-2 pb-3 animate-rise-in">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold text-muted-foreground">需要确认选项</span>
        {confirmation.source === "subagent" && (
          <span className="rounded-full border border-border/60 bg-muted/35 px-2 py-0.5 text-[11px] font-medium text-muted-foreground">
            来自子智能体：{confirmation.subagentName ?? "未命名"}
          </span>
        )}
      </div>
      <div className="mt-2 text-sm leading-6 text-foreground/90">{confirmation.question}</div>
      <div className="mt-2 flex flex-wrap gap-2">
        {confirmation.options.map((option) => (
          <button
            key={option.id}
            type="button"
            className={cn(
              "rounded-lg border px-3 py-1.5 text-left text-sm transition",
              selectedOptionId === option.id && !custom
                ? "border-accent/40 bg-accent/10 text-accent"
                : "border-border/60 bg-background/45 hover:border-accent/25 hover:bg-muted/45",
            )}
            onClick={() => {
              setSelectedOptionId(option.id);
              setCustomValue("");
            }}
          >
            <span className="font-medium">{option.label}</span>
            {option.description && (
              <span className="ml-2 text-xs text-muted-foreground">{option.description}</span>
            )}
          </button>
        ))}
      </div>
      {confirmation.allowCustom && (
        <input
          className="mt-2 h-8 w-full rounded-lg border border-border/60 bg-background/45 px-3 text-sm outline-none transition placeholder:text-muted-foreground focus:border-accent/35 focus:ring-2 focus:ring-accent/15"
          value={customValue}
          onChange={(event) => {
            setCustomValue(event.target.value);
            if (event.target.value.trim()) setSelectedOptionId(undefined);
          }}
          placeholder="输入自定义选项..."
        />
      )}
      <div className="mt-2 flex justify-end gap-2">
        <Button size="sm" variant="ghost" disabled={submitting} onClick={() => void submit(true)}>
          取消
        </Button>
        <Button size="sm" variant="primary" disabled={submitting || !canSubmit} onClick={() => void submit(false)}>
          确认
        </Button>
      </div>
    </div>
  );
}

function SettingsDialog({
  open,
  onOpenChange,
  children,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  children: React.ReactNode;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45 backdrop-blur-md data-[state=open]:animate-in data-[state=open]:fade-in-0" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(1080px,calc(100vw-56px))] -translate-x-1/2 -translate-y-1/2 overflow-hidden rounded-xl border bg-panel-strong shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
          <Dialog.Title className="sr-only">设置</Dialog.Title>
          <Dialog.Close asChild>
            <Button className="absolute right-3 top-3 z-10 size-8 rounded-xl" size="icon" variant="ghost" aria-label="关闭设置">
              <X className="size-4" />
            </Button>
          </Dialog.Close>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function SettingsPanel({
  title,
  description,
  children,
  wide,
}: {
  title: string;
  description: string;
  children: React.ReactNode;
  wide?: boolean;
}) {
  return (
    <section className={cn("mx-auto space-y-4", wide ? "max-w-6xl" : "max-w-3xl")}>
      <div>
        <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
        <p className="mt-1 text-sm text-muted-foreground">{description}</p>
      </div>
      <div className="space-y-3">{children}</div>
    </section>
  );
}

function TextField({
  label,
  type = "text",
  value,
  placeholder,
  onChange,
}: {
  label: string;
  type?: string;
  value: string;
  placeholder?: string;
  onChange: (value: string) => void;
}) {
  return (
    <label className="block text-xs font-medium text-muted-foreground">
      <span className="mb-2 block">{label}</span>
      <input
        type={type}
        value={value}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className="h-9 w-full rounded-lg border bg-panel-strong px-3 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
      />
    </label>
  );
}

function TextareaField({
  label,
  value,
  placeholder,
  onChange,
}: {
  label: string;
  value: string;
  placeholder?: string;
  onChange: (value: string) => void;
}) {
  return (
    <label className="block text-xs font-medium text-muted-foreground">
      <span className="mb-2 block">{label}</span>
      <textarea
        value={value}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        rows={4}
        className="w-full resize-none rounded-lg border bg-panel-strong px-3 py-2 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
      />
    </label>
  );
}

function RangeLabel({ label, value, onChange }: { label: string; value: number; onChange: (value: number) => void }) {
  return (
    <label className="space-y-2 text-xs text-muted-foreground">
      <div className="flex justify-between">
        <span>{label}</span>
        <span>{value.toFixed(1)}</span>
      </div>
      <input
        className="w-full accent-[hsl(var(--accent))]"
        min="0"
        max="2"
        step="0.1"
        type="range"
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}
