import { create } from "zustand";
import type {
  AgentDefinition,
  AppRunEvent,
  ChatRun,
  Conversation,
  DocumentActivity,
  McpProfile,
  McpServerConfig,
  McpToolApprovalEvent,
  Message,
  OptionConfirmationEvent,
  ProviderConfig,
  SubagentRun,
  TaskList,
  TraceNode,
  ToolCall,
} from "./types";

export type MessageDeltaBatchItem = {
  conversationId?: string;
  messageId: string;
  delta: string;
};

const isActiveRun = (run?: ChatRun) => run?.status === "running" || run?.status === "waitingApproval";

interface AppState {
  theme: "light" | "dark";
  conversationsById: Record<string, Conversation>;
  conversationIds: string[];
  conversations: Conversation[];
  messagesById: Record<string, Message>;
  messageIdsByConversationId: Record<string, string[]>;
  runsById: Record<string, ChatRun>;
  activeRunIdByConversationId: Record<string, string | undefined>;
  pendingCancellationByRunId: Record<string, { requestedAt: string }>;
  toolCallsByRunId: Record<string, ToolCall[]>;
  subagentRunsByConversationId: Record<string, SubagentRun[]>;
  documentActivitiesByConversationId: Record<string, DocumentActivity[]>;
  traceNodesByConversationId: Record<string, TraceNode[]>;
  taskListByConversationId: Record<string, TaskList | undefined>;
  approvalsByConversationId: Record<string, McpToolApprovalEvent[]>;
  optionConfirmationsByConversationId: Record<string, OptionConfirmationEvent[]>;
  optionConfirmationResultsByMessageId: Record<string, OptionConfirmationEvent[]>;
  draftsByConversationId: Record<string, string>;
  draftModelByConversationId: Record<string, string>;
  providers: ProviderConfig[];
  agents: AgentDefinition[];
  mcpServers: McpServerConfig[];
  mcpProfiles: McpProfile[];
  activeConversationId?: string;
  setTheme: (theme: "light" | "dark") => void;
  hydrate: (payload: {
    conversations: Conversation[];
    providers: ProviderConfig[];
    agents?: AgentDefinition[];
    mcpServers: McpServerConfig[];
    mcpProfiles: McpProfile[];
  }) => void;
  setActiveConversation: (id: string) => void;
  setConversationDraft: (conversationId: string, draft: string) => void;
  clearConversationDraft: (conversationId: string) => void;
  setConversationDraftModel: (conversationId: string, modelValue: string) => void;
  clearConversationDraftModel: (conversationId: string) => void;
  setMessages: (conversationId: string, messages: Message[]) => void;
  upsertMessages: (messages: Message[]) => void;
  setRuns: (conversationId: string, runs: ChatRun[]) => void;
  setToolCalls: (conversationId: string, toolCalls: ToolCall[]) => void;
  setSubagentRuns: (conversationId: string, runs: SubagentRun[]) => void;
  setDocumentActivities: (conversationId: string, activities: DocumentActivity[]) => void;
  setTraceNodes: (conversationId: string, nodes: TraceNode[]) => void;
  setOptionConfirmations: (conversationId: string, confirmations: OptionConfirmationEvent[]) => void;
  setTaskList: (conversationId: string, taskList: TaskList | undefined) => void;
  upsertConversation: (conversation: Conversation) => void;
  removeConversation: (conversationId: string) => void;
  upsertProvider: (provider: ProviderConfig) => void;
  upsertAgent: (agent: AgentDefinition) => void;
  removeAgent: (agentId: string) => void;
  upsertMcpServer: (server: McpServerConfig) => void;
  removeMcpServer: (serverId: string) => void;
  upsertMessage: (message: Message) => void;
  appendDeltaBatch: (items: MessageDeltaBatchItem[]) => void;
  markMessage: (conversationId: string, messageId: string, patch: Partial<Message>) => void;
  upsertRun: (run: ChatRun) => void;
  requestRunCancellation: (runId: string) => void;
  resolveRunCancellation: (runId: string) => void;
  upsertToolCall: (toolCall: ToolCall) => void;
  upsertSubagentRun: (run: SubagentRun) => void;
  upsertDocumentActivity: (activity: DocumentActivity) => void;
  upsertTraceNode: (node: TraceNode) => void;
  applyRunEvent: (event: AppRunEvent) => void;
}

function sortConversations(items: Conversation[]) {
  return [...items].sort((a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt));
}

function normalizeConversation(conversation: Conversation): Conversation {
  return {
    ...conversation,
    quickPanelMcpEnabled: conversation.quickPanelMcpEnabled ?? undefined,
  };
}

function buildConversationState(conversations: Conversation[]) {
  const sorted = sortConversations(conversations.map(normalizeConversation));
  return {
    conversationsById: Object.fromEntries(sorted.map((conversation) => [conversation.id, conversation])),
    conversationIds: sorted.map((conversation) => conversation.id),
    conversations: sorted,
  };
}

function hasTaskListItems(taskList: TaskList | undefined): taskList is TaskList {
  return (taskList?.items.length ?? 0) > 0;
}

function firstRegularConversationId(conversations: Conversation[]) {
  return (
    conversations.find((conversation) => conversation.quickPanelMcpEnabled === undefined) ??
    conversations[0]
  )?.id;
}

function sortMessageIds(ids: string[], messagesById: Record<string, Message>) {
  return [...ids].sort((left, right) => {
    const leftMessage = messagesById[left];
    const rightMessage = messagesById[right];
    return (leftMessage?.sequence ?? 0) - (rightMessage?.sequence ?? 0);
  });
}

function mergeMessages(
  state: Pick<AppState, "messagesById" | "messageIdsByConversationId">,
  messages: Message[],
  replaceConversationId?: string,
) {
  let messagesById = state.messagesById;
  let messageIdsByConversationId = state.messageIdsByConversationId;
  const touchedConversationIds = new Set<string>();

  if (replaceConversationId !== undefined) {
    const oldIds = state.messageIdsByConversationId[replaceConversationId] ?? [];
    if (oldIds.length > 0) {
      messagesById = { ...messagesById };
      for (const id of oldIds) {
        delete messagesById[id];
      }
    }
    messageIdsByConversationId = { ...messageIdsByConversationId, [replaceConversationId]: [] };
    touchedConversationIds.add(replaceConversationId);
  }

  for (const message of messages) {
    if (messagesById === state.messagesById) {
      messagesById = { ...messagesById };
    }
    if (messageIdsByConversationId === state.messageIdsByConversationId) {
      messageIdsByConversationId = { ...messageIdsByConversationId };
    }
    messagesById[message.id] = message;
    const ids = messageIdsByConversationId[message.conversationId] ?? [];
    if (!ids.includes(message.id)) {
      messageIdsByConversationId[message.conversationId] = [...ids, message.id];
    }
    touchedConversationIds.add(message.conversationId);
  }

  if (messagesById !== state.messagesById || messageIdsByConversationId !== state.messageIdsByConversationId) {
    for (const conversationId of touchedConversationIds) {
      const ids = messageIdsByConversationId[conversationId] ?? [];
      messageIdsByConversationId[conversationId] = sortMessageIds(ids, messagesById);
    }
  }

  return { messagesById, messageIdsByConversationId };
}

function patchActiveRunMap(
  active: Record<string, string | undefined>,
  run: ChatRun,
) {
  if (isActiveRun(run)) {
    return { ...active, [run.conversationId]: run.id };
  }
  if (active[run.conversationId] === run.id) {
    const { [run.conversationId]: _removed, ...rest } = active;
    return rest;
  }
  return active;
}

function clearPendingCancellation(
  pending: Record<string, { requestedAt: string }>,
  runId: string,
) {
  if (!pending[runId]) return pending;
  const { [runId]: _removed, ...rest } = pending;
  return rest;
}

export const useAppStore = create<AppState>((set) => ({
  theme:
    typeof window === "undefined"
      ? "dark"
      : ((window.localStorage.getItem("tinya:theme") as "light" | "dark" | null) ?? "dark"),
  conversationsById: {},
  conversationIds: [],
  conversations: [],
  messagesById: {},
  messageIdsByConversationId: {},
  runsById: {},
  activeRunIdByConversationId: {},
  pendingCancellationByRunId: {},
  toolCallsByRunId: {},
  subagentRunsByConversationId: {},
  documentActivitiesByConversationId: {},
  traceNodesByConversationId: {},
  taskListByConversationId: {},
  approvalsByConversationId: {},
  optionConfirmationsByConversationId: {},
  optionConfirmationResultsByMessageId: {},
  draftsByConversationId: {},
  draftModelByConversationId: {},
  providers: [],
  agents: [],
  mcpServers: [],
  mcpProfiles: [],
  setTheme: (theme) => {
    window.localStorage.setItem("tinya:theme", theme);
    set({ theme });
  },
  hydrate: (payload) =>
    set((state) => {
      const conversationState = buildConversationState(payload.conversations);
      return {
        ...conversationState,
        providers: payload.providers,
        agents: payload.agents ?? state.agents,
        mcpServers: payload.mcpServers,
        mcpProfiles: payload.mcpProfiles,
        activeConversationId:
          state.activeConversationId ?? firstRegularConversationId(conversationState.conversations),
      };
    }),
  setActiveConversation: (id) => set({ activeConversationId: id }),
  setConversationDraft: (conversationId, draft) =>
    set((state) => ({
      draftsByConversationId: {
        ...state.draftsByConversationId,
        [conversationId]: draft,
      },
    })),
  clearConversationDraft: (conversationId) =>
    set((state) => {
      if (!state.draftsByConversationId[conversationId]) return {};
      const { [conversationId]: _removed, ...draftsByConversationId } = state.draftsByConversationId;
      return { draftsByConversationId };
    }),
  setConversationDraftModel: (conversationId, modelValue) =>
    set((state) => ({
      draftModelByConversationId: {
        ...state.draftModelByConversationId,
        [conversationId]: modelValue,
      },
    })),
  clearConversationDraftModel: (conversationId) =>
    set((state) => {
      if (!state.draftModelByConversationId[conversationId]) return {};
      const { [conversationId]: _removed, ...draftModelByConversationId } = state.draftModelByConversationId;
      return { draftModelByConversationId };
    }),
  setMessages: (conversationId, messages) =>
    set((state) => mergeMessages(state, messages, conversationId)),
  upsertMessages: (messages) =>
    set((state) => mergeMessages(state, messages)),
  setRuns: (_conversationId, runs) =>
    set((state) => {
      let activeRunIdByConversationId = { ...state.activeRunIdByConversationId };
      let pendingCancellationByRunId = state.pendingCancellationByRunId;
      const runsById = { ...state.runsById };
      for (const run of runs) {
        runsById[run.id] = run;
        activeRunIdByConversationId = patchActiveRunMap(activeRunIdByConversationId, run);
        if (!isActiveRun(run)) {
          pendingCancellationByRunId = clearPendingCancellation(pendingCancellationByRunId, run.id);
        }
      }
      return { runsById, activeRunIdByConversationId, pendingCancellationByRunId };
    }),
  setToolCalls: (_conversationId, toolCalls) =>
    set((state) => {
      const toolCallsByRunId = { ...state.toolCallsByRunId };
      for (const toolCall of toolCalls) {
        const items = toolCallsByRunId[toolCall.runId] ?? [];
        toolCallsByRunId[toolCall.runId] = items.some((item) => item.id === toolCall.id)
          ? items.map((item) => (item.id === toolCall.id ? toolCall : item))
          : [...items, toolCall];
      }
      return { toolCallsByRunId };
    }),
  setSubagentRuns: (conversationId, runs) =>
    set((state) => ({
      subagentRunsByConversationId: {
        ...state.subagentRunsByConversationId,
        [conversationId]: [...runs].sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt)),
      },
    })),
  setDocumentActivities: (conversationId, activities) =>
    set((state) => ({
      documentActivitiesByConversationId: {
        ...state.documentActivitiesByConversationId,
        [conversationId]: [...activities].sort(
          (left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt),
        ),
      },
    })),
  setTraceNodes: (conversationId, nodes) =>
    set((state) => ({
      traceNodesByConversationId: {
        ...state.traceNodesByConversationId,
        [conversationId]: [...nodes].sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt)),
      },
    })),
  setOptionConfirmations: (conversationId, confirmations) =>
    set((state) => {
      const pending = confirmations.filter((item) => !item.resolvedAt);
      const resolved = confirmations.filter((item) => item.resolvedAt);
      const resultEntries = resolved.reduce<Record<string, OptionConfirmationEvent[]>>((entries, item) => {
        const items = entries[item.messageId] ?? state.optionConfirmationResultsByMessageId[item.messageId] ?? [];
        entries[item.messageId] = [
          ...items.filter((existing) => existing.confirmationId !== item.confirmationId),
          item,
        ].sort((left, right) =>
          Date.parse(left.resolvedAt ?? left.createdAt) - Date.parse(right.resolvedAt ?? right.createdAt),
        );
        return entries;
      }, {});
      return {
        optionConfirmationsByConversationId: {
          ...state.optionConfirmationsByConversationId,
          [conversationId]: [...pending].sort(
            (left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt),
          ),
        },
        optionConfirmationResultsByMessageId: {
          ...state.optionConfirmationResultsByMessageId,
          ...resultEntries,
        },
      };
    }),
  setTaskList: (conversationId, taskList) =>
    set((state) => ({
      taskListByConversationId: {
        ...state.taskListByConversationId,
        [conversationId]: hasTaskListItems(taskList) ? taskList : undefined,
      },
    })),
  upsertConversation: (conversation) =>
    set((state) =>
      buildConversationState([
        normalizeConversation(conversation),
        ...state.conversations.filter((item) => item.id !== conversation.id),
      ]),
    ),
  removeConversation: (conversationId) =>
    set((state) => {
      const removedIds = state.messageIdsByConversationId[conversationId] ?? [];
      const messagesById = { ...state.messagesById };
      for (const messageId of removedIds) {
        delete messagesById[messageId];
      }
      const { [conversationId]: _removedMessageIds, ...messageIdsByConversationId } = state.messageIdsByConversationId;
      const { [conversationId]: _removedActiveRun, ...activeRunIdByConversationId } = state.activeRunIdByConversationId;
      const { [conversationId]: _removedTaskList, ...taskListByConversationId } = state.taskListByConversationId;
      const { [conversationId]: _removedSubagents, ...subagentRunsByConversationId } = state.subagentRunsByConversationId;
      const { [conversationId]: _removedDocumentActivities, ...documentActivitiesByConversationId } =
        state.documentActivitiesByConversationId;
      const { [conversationId]: _removedTraceNodes, ...traceNodesByConversationId } = state.traceNodesByConversationId;
      const { [conversationId]: _removedApprovals, ...approvalsByConversationId } = state.approvalsByConversationId;
      const { [conversationId]: _removedConfirmations, ...optionConfirmationsByConversationId } =
        state.optionConfirmationsByConversationId;
      const optionConfirmationResultsByMessageId = { ...state.optionConfirmationResultsByMessageId };
      for (const messageId of removedIds) {
        delete optionConfirmationResultsByMessageId[messageId];
      }
      const { [conversationId]: _removedDraft, ...draftsByConversationId } = state.draftsByConversationId;
      const { [conversationId]: _removedDraftModel, ...draftModelByConversationId } = state.draftModelByConversationId;
      const conversations = state.conversations.filter((item) => item.id !== conversationId);
      return {
        ...buildConversationState(conversations),
        messagesById,
        messageIdsByConversationId,
        activeRunIdByConversationId,
        taskListByConversationId,
        subagentRunsByConversationId,
        documentActivitiesByConversationId,
        traceNodesByConversationId,
        approvalsByConversationId,
        optionConfirmationsByConversationId,
        optionConfirmationResultsByMessageId,
        draftsByConversationId,
        draftModelByConversationId,
        activeConversationId:
          state.activeConversationId === conversationId
            ? firstRegularConversationId(conversations)
            : state.activeConversationId,
      };
    }),
  upsertProvider: (provider) =>
    set((state) => {
      const existingIndex = state.providers.findIndex((item) => item.id === provider.id);
      if (existingIndex === -1) {
        return { providers: [provider, ...state.providers] };
      }
      return {
        providers: state.providers.map((item, index) => (index === existingIndex ? provider : item)),
      };
    }),
  upsertAgent: (agent) =>
    set((state) => ({
      agents: [
        agent,
        ...state.agents.filter((item) => item.id !== agent.id),
      ].sort((left, right) => Number(right.builtIn) - Number(left.builtIn) || left.name.localeCompare(right.name)),
    })),
  removeAgent: (agentId) =>
    set((state) => ({
      agents: state.agents.filter((item) => item.id !== agentId),
    })),
  upsertMcpServer: (server) =>
    set((state) => {
      const existingIndex = state.mcpServers.findIndex((item) => item.id === server.id);
      if (existingIndex === -1) {
        return { mcpServers: [server, ...state.mcpServers] };
      }
      return {
        mcpServers: state.mcpServers.map((item, index) => (index === existingIndex ? server : item)),
      };
    }),
  removeMcpServer: (serverId) =>
    set((state) => ({
      mcpServers: state.mcpServers.filter((item) => item.id !== serverId),
    })),
  upsertMessage: (message) =>
    set((state) => mergeMessages(state, [message])),
  appendDeltaBatch: (items) =>
    set((state) => {
      if (items.length === 0) return {};
      const deltasByMessageId: Record<string, string> = {};
      for (const item of items) {
        deltasByMessageId[item.messageId] = (deltasByMessageId[item.messageId] ?? "") + item.delta;
      }
      let changed = false;
      const messagesById = { ...state.messagesById };
      for (const [messageId, delta] of Object.entries(deltasByMessageId)) {
        const message = state.messagesById[messageId];
        if (!message || message.status === "cancelled") continue;
        messagesById[messageId] = {
          ...message,
          content: message.content + delta,
          status: "streaming",
        };
        changed = true;
      }
      return changed ? { messagesById } : {};
    }),
  markMessage: (_conversationId, messageId, patch) =>
    set((state) => {
      const message = state.messagesById[messageId];
      if (!message) return {};
      return {
        messagesById: {
          ...state.messagesById,
          [messageId]: { ...message, ...patch },
        },
      };
    }),
  upsertRun: (run) =>
    set((state) => ({
      runsById: { ...state.runsById, [run.id]: run },
      activeRunIdByConversationId: patchActiveRunMap(state.activeRunIdByConversationId, run),
      pendingCancellationByRunId: isActiveRun(run)
        ? state.pendingCancellationByRunId
        : clearPendingCancellation(state.pendingCancellationByRunId, run.id),
    })),
  requestRunCancellation: (runId) =>
    set((state) => ({
      pendingCancellationByRunId: {
        ...state.pendingCancellationByRunId,
        [runId]: { requestedAt: new Date().toISOString() },
      },
    })),
  resolveRunCancellation: (runId) =>
    set((state) => ({
      pendingCancellationByRunId: clearPendingCancellation(state.pendingCancellationByRunId, runId),
    })),
  upsertToolCall: (toolCall) =>
    set((state) => {
      const items = state.toolCallsByRunId[toolCall.runId] ?? [];
      const next = items.some((item) => item.id === toolCall.id)
        ? items.map((item) => (item.id === toolCall.id ? toolCall : item))
        : [...items, toolCall];
      return { toolCallsByRunId: { ...state.toolCallsByRunId, [toolCall.runId]: next } };
    }),
  upsertSubagentRun: (run) =>
    set((state) => {
      const items = state.subagentRunsByConversationId[run.conversationId] ?? [];
      const next = items.some((item) => item.id === run.id)
        ? items.map((item) => (item.id === run.id ? run : item))
        : [...items, run];
      return {
        subagentRunsByConversationId: {
          ...state.subagentRunsByConversationId,
          [run.conversationId]: next.sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt)),
        },
      };
    }),
  upsertDocumentActivity: (activity) =>
    set((state) => {
      const conversationId = activity.conversationId;
      if (!conversationId) return {};
      const items = state.documentActivitiesByConversationId[conversationId] ?? [];
      const next = items.some((item) => item.id === activity.id)
        ? items.map((item) => (item.id === activity.id ? activity : item))
        : [...items, activity];
      return {
        documentActivitiesByConversationId: {
          ...state.documentActivitiesByConversationId,
          [conversationId]: next.sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt)),
        },
      };
    }),
  upsertTraceNode: (node) =>
    set((state) => {
      const items = state.traceNodesByConversationId[node.conversationId] ?? [];
      const next = items.some((item) => item.id === node.id)
        ? items.map((item) => (item.id === node.id ? node : item))
        : [...items, node];
      return {
        traceNodesByConversationId: {
          ...state.traceNodesByConversationId,
          [node.conversationId]: next.sort((left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt)),
        },
      };
    }),
  applyRunEvent: (event) =>
    set((state) => {
      let nextState: Partial<AppState> = {};

      if (event.eventType === "message.delta" && event.messageId && event.delta) {
        const message = state.messagesById[event.messageId];
        if (message && message.status !== "cancelled") {
          nextState.messagesById = {
            ...state.messagesById,
            [event.messageId]: {
              ...message,
              content: message.content + event.delta,
              status: "streaming",
            },
          };
        }
      } else if (event.message) {
        nextState = { ...nextState, ...mergeMessages(state, [event.message]) };
      }

      if (event.run) {
        const pendingCancellationByRunId = isActiveRun(event.run)
          ? state.pendingCancellationByRunId
          : clearPendingCancellation(
              nextState.pendingCancellationByRunId ?? state.pendingCancellationByRunId,
              event.run.id,
            );
        nextState.runsById = { ...state.runsById, [event.run.id]: event.run };
        nextState.activeRunIdByConversationId = patchActiveRunMap(state.activeRunIdByConversationId, event.run);
        nextState.pendingCancellationByRunId = pendingCancellationByRunId;
      }

      if (event.toolCall) {
        const toolCallsByRunId = nextState.toolCallsByRunId ?? state.toolCallsByRunId;
        const items = toolCallsByRunId[event.toolCall.runId] ?? [];
        nextState.toolCallsByRunId = {
          ...toolCallsByRunId,
          [event.toolCall.runId]: items.some((item) => item.id === event.toolCall?.id)
            ? items.map((item) => (item.id === event.toolCall?.id ? event.toolCall! : item))
            : [...items, event.toolCall],
        };
      }

      if (event.taskList) {
        nextState.taskListByConversationId = {
          ...(nextState.taskListByConversationId ?? state.taskListByConversationId),
          [event.conversationId]: hasTaskListItems(event.taskList) ? event.taskList : undefined,
        };
      }

      if (event.subagentRun) {
        const subagentRunsByConversationId =
          nextState.subagentRunsByConversationId ?? state.subagentRunsByConversationId;
        const items = subagentRunsByConversationId[event.subagentRun.conversationId] ?? [];
        const next = items.some((item) => item.id === event.subagentRun?.id)
          ? items.map((item) => (item.id === event.subagentRun?.id ? event.subagentRun! : item))
          : [...items, event.subagentRun];
        nextState.subagentRunsByConversationId = {
          ...subagentRunsByConversationId,
          [event.subagentRun.conversationId]: next.sort(
            (left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt),
          ),
        };
      }

      if (event.documentActivity?.conversationId) {
        const documentActivitiesByConversationId =
          nextState.documentActivitiesByConversationId ?? state.documentActivitiesByConversationId;
        const items = documentActivitiesByConversationId[event.documentActivity.conversationId] ?? [];
        const next = items.some((item) => item.id === event.documentActivity?.id)
          ? items.map((item) => (item.id === event.documentActivity?.id ? event.documentActivity! : item))
          : [...items, event.documentActivity];
        nextState.documentActivitiesByConversationId = {
          ...documentActivitiesByConversationId,
          [event.documentActivity.conversationId]: next.sort(
            (left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt),
          ),
        };
      }

      if (event.traceNode) {
        const traceNodesByConversationId = nextState.traceNodesByConversationId ?? state.traceNodesByConversationId;
        const items = traceNodesByConversationId[event.traceNode.conversationId] ?? [];
        const next = items.some((item) => item.id === event.traceNode?.id)
          ? items.map((item) => (item.id === event.traceNode?.id ? event.traceNode! : item))
          : [...items, event.traceNode];
        nextState.traceNodesByConversationId = {
          ...traceNodesByConversationId,
          [event.traceNode.conversationId]: next.sort(
            (left, right) => Date.parse(left.startedAt) - Date.parse(right.startedAt),
          ),
        };
      }

      if (event.eventType === "approval.requested" && event.approval) {
        const items = state.approvalsByConversationId[event.conversationId] ?? [];
        nextState.approvalsByConversationId = {
          ...state.approvalsByConversationId,
          [event.conversationId]: [
            ...items.filter((item) => item.approvalId !== event.approval?.approvalId),
            event.approval,
          ],
        };
      }

      if (event.eventType === "approval.resolved") {
        const items = state.approvalsByConversationId[event.conversationId] ?? [];
        nextState.approvalsByConversationId = {
          ...state.approvalsByConversationId,
          [event.conversationId]: items.filter((item) => item.toolCallId !== event.toolCallId),
        };
      }

      if (event.eventType === "option_confirmation.requested" && event.optionConfirmation) {
        const items = state.optionConfirmationsByConversationId[event.conversationId] ?? [];
        nextState.optionConfirmationsByConversationId = {
          ...state.optionConfirmationsByConversationId,
          [event.conversationId]: [
            ...items.filter((item) => item.confirmationId !== event.optionConfirmation?.confirmationId),
            event.optionConfirmation,
          ].sort((left, right) => Date.parse(left.createdAt) - Date.parse(right.createdAt)),
        };
      }

      if (event.eventType === "option_confirmation.resolved" && event.optionConfirmation) {
        const items = state.optionConfirmationsByConversationId[event.conversationId] ?? [];
        nextState.optionConfirmationsByConversationId = {
          ...state.optionConfirmationsByConversationId,
          [event.conversationId]: items.filter(
            (item) => item.confirmationId !== event.optionConfirmation?.confirmationId,
          ),
        };
        const resultItems = state.optionConfirmationResultsByMessageId[event.optionConfirmation.messageId] ?? [];
        nextState.optionConfirmationResultsByMessageId = {
          ...state.optionConfirmationResultsByMessageId,
          [event.optionConfirmation.messageId]: [
            ...resultItems.filter((item) => item.confirmationId !== event.optionConfirmation?.confirmationId),
            event.optionConfirmation,
          ].sort((left, right) =>
            Date.parse(left.resolvedAt ?? left.createdAt) - Date.parse(right.resolvedAt ?? right.createdAt),
          ),
        };
      }

      return nextState;
    }),
}));
