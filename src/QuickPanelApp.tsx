import { memo, useEffect, useMemo, useRef, useState } from "react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useShallow } from "zustand/react/shallow";
import {
  ChevronDown,
  CircleStop,
  MessageSquarePlus,
  PanelRight,
  Send,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import { AgentMentionMenu } from "./components/AgentMentionMenu";
import { Button } from "./components/Button";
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
import { useAppStore } from "./lib/store";
import { subscribeBufferedRunEvents } from "./lib/runEventBuffer";
import { commands, subscribeAppUiEvents } from "./lib/tauri";
import type { AgentDefinition, Conversation, Message, ToolCall } from "./lib/types";

function providerModelEnabled(provider: { modelStates?: Record<string, boolean>; modelConfigs?: Record<string, { enabled: boolean }> }, modelId: string) {
  return provider.modelConfigs?.[modelId]?.enabled ?? provider.modelStates?.[modelId] ?? true;
}

function beginWindowDrag(event: React.MouseEvent<HTMLElement>) {
  if (event.button !== 0) return;
  event.preventDefault();
  void getCurrentWindow().startDragging();
}

function sortQuickConversations(items: Conversation[]) {
  return [...items].sort((left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt));
}

const EMPTY_MESSAGE_IDS: string[] = [];
const EMPTY_TOOL_CALLS: ToolCall[] = [];
const QUICK_NEW_CHAT_DRAFT_ID = "__quick_new_chat__";

function ToolCallGroup({ calls }: { calls: ToolCall[] }) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});

  return (
    <div className="space-y-1.5 pl-1">
      {calls.map((call) => {
        const summary = call.result || call.error || call.status;
        const expandable = summary.trim().length > 0 && summary !== "running";
        const open = expanded[call.id];
        return (
          <div
            key={call.id}
            className="overflow-hidden rounded-2xl border border-border/55 bg-panel-strong shadow-[0_8px_24px_hsl(var(--foreground)/0.06)]"
          >
            <button
              type="button"
              onClick={expandable ? () => setExpanded((prev) => ({ ...prev, [call.id]: !prev[call.id] })) : undefined}
              className={cn(
                "flex w-full items-center gap-2 px-3 py-2 text-left text-[11px] text-muted-foreground",
                expandable && "cursor-pointer",
              )}
            >
              <Wrench className="size-3.5 shrink-0 text-accent/85" />
              <span className="truncate font-medium text-foreground">
                {call.serverName} / {call.toolName}
              </span>
              {expandable && (
                <ChevronDown
                  className={cn(
                    "ml-auto size-3 shrink-0 text-muted-foreground transition-transform",
                    open && "rotate-180",
                  )}
                />
              )}
            </button>
            {open && expandable && (
              <div className="border-t border-border/35 px-3 py-2 text-[11px] leading-4 text-muted-foreground whitespace-pre-wrap">
                {summary}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

const QuickMessageBlock = memo(function QuickMessageBlock({
  messageId,
  messageIds,
  actionsDisabled,
  onRetry,
}: {
  messageId: string;
  messageIds: string[];
  actionsDisabled?: boolean;
  onRetry: (message: Message) => void | Promise<void>;
}) {
  const messageData = useAppStore(
    useShallow((state) => {
      const message = state.messagesById[messageId];
      if (!message) return undefined;
      return {
        message,
        messagesById: state.messagesById,
        run: message.runId ? state.runsById[message.runId] : undefined,
      };
    }),
  );
  const message = messageData?.message;
  const calls = useAppStore(
    useShallow((state) =>
      message?.runId
        ? (state.toolCallsByRunId[message.runId] ?? EMPTY_TOOL_CALLS).filter((call) => call.messageId === message.id)
        : EMPTY_TOOL_CALLS,
    ),
  );

  if (!message || !messageData) return null;

  const canShowActions = canShowQuickMessageActions(
    message,
    messageIds.indexOf(messageId),
    messageIds,
    messageData.messagesById,
    messageData.run?.status,
  );

  return (
    <div className="space-y-1">
      <MessageBubble message={message} />
      {canShowActions && (
        <MessageActions
          message={message}
          actions={["copy", "retry"]}
          disabled={actionsDisabled}
          onRetry={onRetry}
        />
      )}
      {message.role === "assistant" && calls.length > 0 && <ToolCallGroup calls={calls} />}
    </div>
  );
});

function canShowQuickMessageActions(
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

function QuickEmptyState({ onStart }: { onStart: (value: string) => void }) {
  return (
    <div className="grid h-full place-items-center px-6 text-center">
      <div className="max-w-xs space-y-4">
        <div className="mx-auto grid size-11 place-items-center rounded-2xl bg-accent/14 text-accent">
          <Sparkles className="size-5" />
        </div>
        <div className="space-y-1.5">
          <p className="text-sm font-semibold">快捷会话</p>
          <p className="text-xs leading-5 text-muted-foreground">
            默认关闭 MCP，适合快速问答、临时草稿和低打断场景。
          </p>
        </div>
        <div className="flex flex-wrap justify-center gap-1.5">
          {["总结这段文字", "解释这段代码", "写一封简短邮件"].map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => onStart(prompt)}
              className="rounded-full border border-border/60 bg-panel-strong px-2.5 py-1 text-[11px] text-muted-foreground transition hover:border-accent/30 hover:text-foreground"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

export function QuickPanelApp() {
  const theme = useAppStore((state) => state.theme);
  const conversations = useAppStore((state) => state.conversations);
  const providers = useAppStore((state) => state.providers);
  const agents = useAppStore((state) => state.agents);
  const runsById = useAppStore((state) => state.runsById);
  const activeRunIdByConversationId = useAppStore((state) => state.activeRunIdByConversationId);
  const pendingCancellationByRunId = useAppStore((state) => state.pendingCancellationByRunId);
  const hydrate = useAppStore((state) => state.hydrate);
  const setTheme = useAppStore((state) => state.setTheme);
  const setActiveConversation = useAppStore((state) => state.setActiveConversation);
  const setConversationDraft = useAppStore((state) => state.setConversationDraft);
  const clearConversationDraft = useAppStore((state) => state.clearConversationDraft);
  const setConversationDraftModel = useAppStore((state) => state.setConversationDraftModel);
  const clearConversationDraftModel = useAppStore((state) => state.clearConversationDraftModel);
  const setMessages = useAppStore((state) => state.setMessages);
  const upsertMessages = useAppStore((state) => state.upsertMessages);
  const setRuns = useAppStore((state) => state.setRuns);
  const setToolCalls = useAppStore((state) => state.setToolCalls);
  const upsertConversation = useAppStore((state) => state.upsertConversation);
  const removeConversation = useAppStore((state) => state.removeConversation);
  const upsertRun = useAppStore((state) => state.upsertRun);
  const requestRunCancellation = useAppStore((state) => state.requestRunCancellation);
  const resolveRunCancellation = useAppStore((state) => state.resolveRunCancellation);
  const appendDeltaBatch = useAppStore((state) => state.appendDeltaBatch);
  const applyRunEvent = useAppStore((state) => state.applyRunEvent);

  const [activeConvId, setActiveConvId] = useState<string | undefined>();
  const [forceScrollKey, setForceScrollKey] = useState(0);
  const [agentMentionIndex, setAgentMentionIndex] = useState(0);
  const [agentMentionMenuOpen, setAgentMentionMenuOpen] = useState(false);
  const [activeDraftAgentId, setActiveDraftAgentId] = useState<string | undefined>();
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const agentMentionContainerRef = useRef<HTMLDivElement | null>(null);
  const isComposingNewChatRef = useRef(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const activateQuickConversation = (conversation: Conversation) => {
    isComposingNewChatRef.current = false;
    setActiveConvId(conversation.id);
    setActiveConversation(conversation.id);
    setConversationDraftModel(conversation.id, `${conversation.providerId}:${conversation.modelId}`);
  };

  const bootstrap = useQuery({
    queryKey: ["quick-panel-bootstrap"],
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
    if (!bootstrap.data) return;
    hydrate(bootstrap.data);
    const quickConversation = sortQuickConversations(
      bootstrap.data.conversations.filter((conversation) => conversation.quickPanelMcpEnabled !== undefined),
    )[0];
    if (!quickConversation) return;
    activateQuickConversation(quickConversation);
  }, [bootstrap.data, hydrate, setActiveConversation]);

  useEffect(() => {
    let unsubscribe: (() => void) | undefined;
    let cancelled = false;
    void subscribeBufferedRunEvents({ applyRunEvent, appendDeltaBatch }).then((fn) => {
      if (cancelled) {
        fn();
      } else {
        unsubscribe = fn;
      }
    });
    return () => {
      cancelled = true;
      unsubscribe?.();
    };
  }, [appendDeltaBatch, applyRunEvent]);

  useEffect(() => {
    let unsubscribe: (() => void) | undefined;
    let cancelled = false;
    void subscribeAppUiEvents({
      onActivateConversation: () => {},
      onFocusQuickPanel: () => inputRef.current?.focus(),
      onThemeChanged: (nextTheme) => setTheme(nextTheme),
      onConversationUpserted: (conversation) => upsertConversation(conversation),
      onConversationSnapshot: (snapshot) => {
        upsertConversation(snapshot.conversation);
        setMessages(snapshot.conversation.id, snapshot.messages);
        setRuns(snapshot.conversation.id, snapshot.runs);
        setToolCalls(snapshot.conversation.id, snapshot.toolCalls);
      },
      onConversationDeleted: (conversationId) => {
        removeConversation(conversationId);
        if (activeConvId === conversationId) {
          setActiveConvId(undefined);
        }
      },
    }).then((fn) => {
      if (cancelled) {
        fn();
      } else {
        unsubscribe = fn;
      }
    });
    return () => {
      cancelled = true;
      unsubscribe?.();
    };
  }, [activeConvId, removeConversation, setMessages, setRuns, setTheme, setToolCalls, upsertConversation]);

  const activeMessageIds = useAppStore(
    useShallow((state) => (activeConvId ? (state.messageIdsByConversationId[activeConvId] ?? EMPTY_MESSAGE_IDS) : EMPTY_MESSAGE_IDS)),
  );
  const hasLoadedActiveMessages = useAppStore((state) =>
    activeConvId ? Object.prototype.hasOwnProperty.call(state.messageIdsByConversationId, activeConvId) : false,
  );
  const currentRunId = activeConvId ? activeRunIdByConversationId[activeConvId] : undefined;
  const currentRun = currentRunId ? runsById[currentRunId] : undefined;
  const isStreaming = currentRun?.status === "running" || currentRun?.status === "waitingApproval";
  const isStopping = currentRunId ? !!pendingCancellationByRunId[currentRunId] : false;
  const quickConversations = useMemo(
    () => sortQuickConversations(conversations.filter((conversation) => conversation.quickPanelMcpEnabled !== undefined)),
    [conversations],
  );

  useEffect(() => {
    if (activeConvId || isComposingNewChatRef.current) return;
    const quickConversation = quickConversations[0];
    if (!quickConversation) return;
    activateQuickConversation(quickConversation);
  }, [activeConvId, quickConversations, setActiveConversation]);

  const enabledProviders = useMemo(() => providers.filter((provider) => provider.enabled), [providers]);
  const modelOptions = useMemo(
    () =>
      enabledProviders.flatMap((provider) =>
        (provider.modelIds?.length ? provider.modelIds : [provider.defaultModel])
          .filter((model) => providerModelEnabled(provider, model))
          .map((model) => ({
            label: model,
            value: `${provider.id}:${model}`,
            model,
            providerId: provider.id,
            group: provider.label,
          })),
      ),
    [enabledProviders],
  );

  const draftConversationId = activeConvId ?? QUICK_NEW_CHAT_DRAFT_ID;
  const draft = useAppStore((state) => state.draftsByConversationId[draftConversationId] ?? "");
  const selectedModelValue = useAppStore((state) => state.draftModelByConversationId[draftConversationId] ?? "");
  const selectedModelOption = modelOptions.find((option) => option.value === selectedModelValue) ?? modelOptions[0];
  const selectedModelId = selectedModelOption?.model ?? "";
  const setDraft = (value: string | ((current: string) => string), conversationId = draftConversationId) => {
    const current = useAppStore.getState().draftsByConversationId[conversationId] ?? "";
    setConversationDraft(conversationId, typeof value === "function" ? value(current) : value);
  };
  const selectedDraftAgent = useMemo(
    () => agents.find((agent) => agent.id === activeDraftAgentId && agent.enabled) ?? resolveMentionedAgent(draft, agents),
    [activeDraftAgentId, agents, draft],
  );
  const agentMentionOptions = useMemo(() => filterAgentMentionOptions(draft, agents), [agents, draft]);
  const visibleAgentMentionOptions = agentMentionMenuOpen ? agentMentionOptions : [];
  const canSend = stripFirstAgentMention(draft, agents).trim().length > 0 && !isStreaming && selectedModelId.length > 0;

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
  const refreshQuickConversation = async (conversationId: string) => {
    const [messages, runs, toolCalls] = await Promise.all([
      commands.listMessages(conversationId),
      commands.listRuns(conversationId),
      commands.listToolCalls(conversationId),
    ]);
    setMessages(conversationId, messages);
    setRuns(conversationId, runs);
    setToolCalls(conversationId, toolCalls);
  };
  const handleRetryMessage = async (message: Message) => {
    const result = await commands.retryMessage(message.conversationId, message.id);
    upsertRun(result.run);
    upsertMessages([result.userMessage, result.assistantMessage]);
    await refreshQuickConversation(message.conversationId);
    setForceScrollKey((value) => value + 1);
  };

  useEffect(() => {
    const node = inputRef.current;
    if (!node) return;
    node.style.height = "0px";
    node.style.height = `${Math.min(node.scrollHeight, 120)}px`;
  }, [draft]);

  useEffect(() => {
    if (selectedModelValue || !modelOptions[0]) return;
    setConversationDraftModel(draftConversationId, modelOptions[0].value);
  }, [draftConversationId, modelOptions, selectedModelValue, setConversationDraftModel]);

  useEffect(() => {
    if (!activeConvId) return;
    if (!hasLoadedActiveMessages) {
      void commands.listMessages(activeConvId).then((items) => {
        setMessages(activeConvId, items);
      });
    }
    void commands.listRuns(activeConvId).then((items) => setRuns(activeConvId, items));
    void commands.listToolCalls(activeConvId).then((items) => setToolCalls(activeConvId, items));
  }, [activeConvId, hasLoadedActiveMessages, setMessages, setRuns, setToolCalls]);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  useEffect(() => {
    if (!activeConvId) return;
    const activeConversation =
      quickConversations.find((conversation) => conversation.id === activeConvId) ??
      useAppStore.getState().conversationsById[activeConvId];
    if (!activeConversation || activeConversation.quickPanelMcpEnabled === undefined) {
      setActiveConvId(undefined);
      return;
    }
    setConversationDraftModel(activeConversation.id, `${activeConversation.providerId}:${activeConversation.modelId}`);
  }, [activeConvId, modelOptions, quickConversations]);

  const persistQuickConversation = async (payload: Partial<Conversation> & { id: string }) => {
    const conversation = await commands.updateConversation(payload);
    upsertConversation(conversation);
    return conversation;
  };

  const startChat = useMutation({
    mutationFn: async (content: string) => {
      let conversationId = activeConvId;
      if (!conversationId) {
        const provider = enabledProviders.find((item) => item.id === selectedModelOption?.providerId);
        const conversation = await commands.createConversation({
          title: "新会话",
          providerId: provider?.id,
          modelId: selectedModelId,
          quickPanelMcpEnabled: false,
        });
        upsertConversation(conversation);
        isComposingNewChatRef.current = false;
        setActiveConvId(conversation.id);
        setActiveConversation(conversation.id);
        setMessages(conversation.id, []);
        conversationId = conversation.id;
      } else {
        const activeConversation =
          quickConversations.find((conversation) => conversation.id === conversationId) ??
          useAppStore.getState().conversationsById[conversationId];
        if (activeConversation?.quickPanelMcpEnabled) {
          await persistQuickConversation({
            id: conversationId,
            quickPanelMcpEnabled: false,
          });
        }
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
      clearConversationDraft(QUICK_NEW_CHAT_DRAFT_ID);
      clearConversationDraftModel(QUICK_NEW_CHAT_DRAFT_ID);
      setActiveDraftAgentId(undefined);
      setForceScrollKey((value) => value + 1);
    },
  });

  const handleStopChat = (runId: string) => {
    requestRunCancellation(runId);
    void commands.cancelRun(runId).catch(() => resolveRunCancellation(runId));
  };

  const handleClose = () => {
    void commands.hideQuickPanel();
  };

  const resolveMainConversationTarget = async () => {
    const state = useAppStore.getState();
    if (activeConvId && (state.messageIdsByConversationId[activeConvId]?.length ?? 0) > 0) {
      return activeConvId;
    }

    const candidates = [...Object.values(state.conversationsById), ...conversations]
      .filter((conversation) => conversation.quickPanelMcpEnabled !== undefined)
      .filter((conversation, index, items) => items.findIndex((item) => item.id === conversation.id) === index)
      .sort((left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt));

    for (const conversation of candidates) {
      const cachedMessageIds = state.messageIdsByConversationId[conversation.id];
      if (cachedMessageIds && cachedMessageIds.length > 0) {
        return conversation.id;
      }
      const snapshotMessages = await commands.listMessages(conversation.id);
      setMessages(conversation.id, snapshotMessages);
      if (snapshotMessages.length > 0) {
        return conversation.id;
      }
    }

    return undefined;
  };

  const handleMoveToMain = async () => {
    const targetConversationId = await resolveMainConversationTarget();
    if (targetConversationId) {
      await commands.showMainWindow(targetConversationId);
    } else {
      await commands.showMainWindow();
    }
    void commands.hideQuickPanel();
  };

  const handleNewChat = () => {
    isComposingNewChatRef.current = true;
    setActiveConvId(undefined);
    inputRef.current?.focus();
  };

  const handleModelChange = (value: string) => {
    setConversationDraftModel(draftConversationId, value);
    const option = modelOptions.find((item) => item.value === value);
    if (!option || !activeConvId) return;
    void persistQuickConversation({
      id: activeConvId,
      providerId: option.providerId,
      modelId: option.model,
    });
  };

  return (
    <main className="h-screen overflow-hidden text-foreground">
      <div
        className="relative grid h-full grid-rows-[auto_minmax(0,1fr)_auto] bg-background"
        onKeyDown={(event) => {
          if (event.key === "Escape") handleClose();
        }}
      >
        <header
          className="flex h-12 items-center gap-3 border-b border-border/40 px-4"
          onMouseDown={beginWindowDrag}
        >
          <div className="pointer-events-none min-w-0 truncate text-[15px] font-semibold leading-none text-muted-foreground">
            快捷会话
          </div>

          <div className="ml-auto flex items-center gap-1.5" onMouseDown={(event) => event.stopPropagation()}>
            <Button
              size="icon"
              variant="ghost"
              className="size-8 rounded-xl"
              onClick={handleNewChat}
              title="新对话"
            >
              <MessageSquarePlus className="size-4" />
            </Button>
            <Button
              size="icon"
              variant="ghost"
              className="size-8 rounded-xl"
              onClick={handleMoveToMain}
              title="转到主窗口"
            >
              <PanelRight className="size-4" />
            </Button>
          </div>
        </header>

        <ChatViewport
          conversationId={activeConvId}
          itemIds={activeMessageIds}
          empty={<QuickEmptyState onStart={(value) => setDraft(value)} />}
          contentClassName="p-4"
          downButtonSize="compact"
          forceScrollKey={forceScrollKey}
          renderItem={(messageId) => (
            <QuickMessageBlock
              key={messageId}
              messageId={messageId}
              messageIds={activeMessageIds}
              actionsDisabled={isStreaming}
              onRetry={handleRetryMessage}
            />
          )}
        />

        <footer className="border-t border-border/40 bg-background/70 p-4">
          <div ref={agentMentionContainerRef} className="relative rounded-xl border border-border/65 bg-panel-strong/92 px-3 py-2.5 shadow-sm transition focus-within:shadow-glow">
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
              rows={1}
              placeholder="输入问题、草稿或指令..."
              className="max-h-[96px] min-h-[34px] w-full resize-none overflow-y-auto bg-transparent px-1 py-0.5 text-[13px] outline-none placeholder:text-muted-foreground"
            />
            <div
              className="mt-1.5 flex items-center justify-between gap-2 border-t border-border/35 pt-2"
              onMouseDown={(event) => event.preventDefault()}
            >
              <div className="min-w-0">
                {selectedDraftAgent && (
                  <span className="inline-flex h-8 max-w-[180px] items-center gap-1.5 rounded-full border border-accent/35 bg-accent/10 pl-2.5 pr-1.5 text-[10px] font-medium text-accent">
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
              <div className="flex shrink-0 items-center gap-2">
              <Select
                className="h-8 w-[200px] rounded-xl bg-background/70 text-[11px]"
                value={selectedModelValue}
                onValueChange={handleModelChange}
                options={modelOptions.map((option) => ({
                  label: option.label,
                  value: option.value,
                  group: option.group,
                }))}
              />
              {isStreaming && currentRunId ? (
                <Button
                  size="sm"
                  variant="danger"
                  className="h-8 rounded-xl px-3"
                  disabled={isStopping}
                  onClick={() => handleStopChat(currentRunId)}
                >
                  <CircleStop className="size-3.5" />
                  {isStopping ? "正在停止..." : "停止"}
                </Button>
              ) : (
                <Button
                  size="sm"
                  variant="primary"
                  className="h-8 rounded-xl px-3"
                  disabled={!canSend}
                  onClick={() => startChat.mutate(draft.trim())}
                >
                  <Send className="size-3.5" />
                  发送
                </Button>
              )}
              </div>
            </div>
          </div>
        </footer>
      </div>
    </main>
  );
}
