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
} from "lucide-react";
import { Button } from "./components/Button";
import { ChatViewport } from "./components/ChatViewport";
import { MessageBubble } from "./components/MessageBubble";
import { Select } from "./components/Select";
import { cn } from "./lib/cn";
import { useAppStore } from "./lib/store";
import { subscribeBufferedRunEvents } from "./lib/runEventBuffer";
import { commands, subscribeAppUiEvents } from "./lib/tauri";
import type { Conversation, ToolCall } from "./lib/types";

function beginWindowDrag(event: React.MouseEvent<HTMLElement>) {
  if (event.button !== 0) return;
  event.preventDefault();
  void getCurrentWindow().startDragging();
}

function sortQuickConversations(items: Conversation[]) {
  return [...items].sort((left, right) => Date.parse(right.createdAt) - Date.parse(left.createdAt));
}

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

const QuickMessageBlock = memo(function QuickMessageBlock({ messageId }: { messageId: string }) {
  const message = useAppStore((state) => state.messagesById[messageId]);
  const calls = useAppStore(
    useShallow((state) =>
      message?.runId
        ? (state.toolCallsByRunId[message.runId] ?? []).filter((call) => call.messageId === message.id)
        : [],
    ),
  );

  if (!message) return null;

  return (
    <div className="space-y-2">
      <MessageBubble message={message} />
      {message.role === "assistant" && calls.length > 0 && <ToolCallGroup calls={calls} />}
    </div>
  );
});

function QuickEmptyState({ onStart }: { onStart: (value: string) => void }) {
  return (
    <div className="grid h-full place-items-center px-6 text-center">
      <div className="max-w-xs space-y-4">
        <div className="mx-auto grid size-11 place-items-center rounded-2xl bg-accent/14 text-accent">
          <Sparkles className="size-5" />
        </div>
        <div className="space-y-1.5">
          <p className="text-sm font-semibold">Quick Chat</p>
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
  const runsById = useAppStore((state) => state.runsById);
  const activeRunIdByConversationId = useAppStore((state) => state.activeRunIdByConversationId);
  const pendingCancellationByRunId = useAppStore((state) => state.pendingCancellationByRunId);
  const hydrate = useAppStore((state) => state.hydrate);
  const setTheme = useAppStore((state) => state.setTheme);
  const setActiveConversation = useAppStore((state) => state.setActiveConversation);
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

  const [draft, setDraft] = useState("");
  const [activeConvId, setActiveConvId] = useState<string | undefined>();
  const [selectedModelValue, setSelectedModelValue] = useState("");
  const [quickPanelMcpEnabled, setQuickPanelMcpEnabled] = useState(false);
  const [forceScrollKey, setForceScrollKey] = useState(0);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const isComposingNewChatRef = useRef(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const activateQuickConversation = (conversation: Conversation) => {
    isComposingNewChatRef.current = false;
    setActiveConvId(conversation.id);
    setActiveConversation(conversation.id);
    setQuickPanelMcpEnabled(conversation.quickPanelMcpEnabled ?? false);
    setSelectedModelValue(`${conversation.providerId}:${conversation.modelId}`);
  };

  const bootstrap = useQuery({
    queryKey: ["quick-panel-bootstrap"],
    queryFn: async () => {
      const [providersData, conversationsData, serversData] = await Promise.all([
        commands.listProviders(),
        commands.listConversations(),
        commands.listMcpServers(),
      ]);
      return {
        providers: providersData,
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
  }, [activeConvId, removeConversation, setTheme, upsertConversation]);

  const activeMessageIds = useAppStore(
    useShallow((state) => (activeConvId ? (state.messageIdsByConversationId[activeConvId] ?? []) : [])),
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
          .filter((model) => provider.modelStates?.[model] ?? true)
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

  const selectedModelOption = modelOptions.find((option) => option.value === selectedModelValue) ?? modelOptions[0];
  const selectedModelId = selectedModelOption?.model ?? "";
  const canSend = draft.trim().length > 0 && !isStreaming && selectedModelId.length > 0;

  useEffect(() => {
    const node = inputRef.current;
    if (!node) return;
    node.style.height = "0px";
    node.style.height = `${Math.min(node.scrollHeight, 120)}px`;
  }, [draft]);

  useEffect(() => {
    if (selectedModelValue || !modelOptions[0]) return;
    setSelectedModelValue(modelOptions[0].value);
  }, [modelOptions, selectedModelValue]);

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
      setQuickPanelMcpEnabled(false);
      setSelectedModelValue(modelOptions[0]?.value ?? "");
      return;
    }
    setQuickPanelMcpEnabled(activeConversation.quickPanelMcpEnabled ?? false);
    setSelectedModelValue(`${activeConversation.providerId}:${activeConversation.modelId}`);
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
          quickPanelMcpEnabled: quickPanelMcpEnabled,
        });
        upsertConversation(conversation);
        isComposingNewChatRef.current = false;
        setActiveConvId(conversation.id);
        setActiveConversation(conversation.id);
        setMessages(conversation.id, []);
        conversationId = conversation.id;
      }
      return commands.startRun({ conversationId, content });
    },
    onSuccess: ({ run, userMessage, assistantMessage }) => {
      upsertRun(run);
      upsertMessages([userMessage, assistantMessage]);
      setDraft("");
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
    setDraft("");
    setQuickPanelMcpEnabled(false);
    setSelectedModelValue(modelOptions[0]?.value ?? "");
    inputRef.current?.focus();
  };

  const handleModelChange = (value: string) => {
    setSelectedModelValue(value);
    const option = modelOptions.find((item) => item.value === value);
    if (!option || !activeConvId) return;
    void persistQuickConversation({
      id: activeConvId,
      providerId: option.providerId,
      modelId: option.model,
    });
  };

  const handleToggleQuickMcp = () => {
    const next = !quickPanelMcpEnabled;
    setQuickPanelMcpEnabled(next);
    if (!activeConvId) return;
    void persistQuickConversation({
      id: activeConvId,
      quickPanelMcpEnabled: next,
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
            Quick Chat
          </div>

          <div className="ml-auto flex items-center gap-1.5" onMouseDown={(event) => event.stopPropagation()}>
            <button
              type="button"
              onClick={handleToggleQuickMcp}
              className={cn(
                "inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-[11px] font-semibold transition",
                quickPanelMcpEnabled
                  ? "border-accent/40 bg-accent/14 text-accent"
                  : "border-border/65 bg-panel-strong text-muted-foreground hover:text-foreground",
              )}
              title={quickPanelMcpEnabled ? "MCP 已开启" : "MCP 已关闭"}
            >
              <span
                className={cn(
                  "size-1.5 rounded-full",
                  quickPanelMcpEnabled ? "bg-accent" : "bg-muted-foreground/55",
                )}
              />
              {quickPanelMcpEnabled ? "MCP On" : "MCP Off"}
            </button>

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
          renderItem={(messageId) => <QuickMessageBlock key={messageId} messageId={messageId} />}
        />

        <footer className="border-t border-border/40 bg-background/70 p-4">
          <div className="rounded-xl border border-border/65 bg-panel-strong/92 px-3 py-2.5 shadow-sm transition focus-within:shadow-glow">
            <textarea
              ref={inputRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && canSend) {
                  event.preventDefault();
                  startChat.mutate(draft.trim());
                }
              }}
              rows={1}
              placeholder="Ask anything..."
              className="max-h-[96px] min-h-[34px] w-full resize-none overflow-y-auto bg-transparent px-1 py-0.5 text-[13px] outline-none placeholder:text-muted-foreground"
            />

            <div className="mt-1.5 flex items-center justify-end gap-2 border-t border-border/35 pt-2">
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
                  {isStopping ? "Stopping..." : "Stop"}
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
                  Send
                </Button>
              )}
            </div>
          </div>
        </footer>
      </div>
    </main>
  );
}
