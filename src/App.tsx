import { memo, type MouseEvent, useEffect, useMemo, useRef, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { emit } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Bot,
  BrainCircuit,
  ChevronDown,
  CheckCircle2,
  CircleStop,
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
  FileText,
  ListTodo,
  Wrench,
  X,
} from "lucide-react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useShallow } from "zustand/react/shallow";
import { Button } from "./components/Button";
import { ChatViewport } from "./components/ChatViewport";
import { MessageBubble } from "./components/MessageBubble";
import { Select } from "./components/Select";
import { cn } from "./lib/cn";
import { commands, subscribeAppUiEvents, subscribeMcpEvents } from "./lib/tauri";
import { subscribeBufferedRunEvents } from "./lib/runEventBuffer";
import { useAppStore } from "./lib/store";
import type {
  Conversation,
  McpServerConfig,
  McpToolApprovalEvent,
  Message,
  ProviderConfig,
  ProviderConfigPayload,
  ProviderType,
  TaskList,
  ToolCall,
} from "./lib/types";

function formatTime(value: string) {
  return new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" }).format(new Date(value));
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

function AnimatedTitle({ value, className }: { value: string; className?: string }) {
  return (
    <span key={value} className={cn("block animate-title-fade truncate leading-inherit", className)}>
      {value}
    </span>
  );
}

export function App() {
  const theme = useAppStore((state) => state.theme);
  const conversations = useAppStore((state) => state.conversations);
  const providers = useAppStore((state) => state.providers);
  const mcpServers = useAppStore((state) => state.mcpServers);
  const activeConversationId = useAppStore((state) => state.activeConversationId);
  const activeRunIdByConversationId = useAppStore((state) => state.activeRunIdByConversationId);
  const runsById = useAppStore((state) => state.runsById);
  const pendingCancellationByRunId = useAppStore((state) => state.pendingCancellationByRunId);
  const approvalsByConversationId = useAppStore((state) => state.approvalsByConversationId);
  const setTheme = useAppStore((state) => state.setTheme);
  const hydrate = useAppStore((state) => state.hydrate);
  const setActiveConversation = useAppStore((state) => state.setActiveConversation);
  const setMessages = useAppStore((state) => state.setMessages);
  const upsertMessages = useAppStore((state) => state.upsertMessages);
  const setRuns = useAppStore((state) => state.setRuns);
  const setToolCalls = useAppStore((state) => state.setToolCalls);
  const setTaskList = useAppStore((state) => state.setTaskList);
  const upsertConversation = useAppStore((state) => state.upsertConversation);
  const removeConversation = useAppStore((state) => state.removeConversation);
  const upsertProvider = useAppStore((state) => state.upsertProvider);
  const upsertMcpServer = useAppStore((state) => state.upsertMcpServer);
  const removeMcpServer = useAppStore((state) => state.removeMcpServer);
  const upsertRun = useAppStore((state) => state.upsertRun);
  const requestRunCancellation = useAppStore((state) => state.requestRunCancellation);
  const resolveRunCancellation = useAppStore((state) => state.resolveRunCancellation);
  const appendDeltaBatch = useAppStore((state) => state.appendDeltaBatch);
  const applyRunEvent = useAppStore((state) => state.applyRunEvent);
  const [draft, setDraft] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [isComposingNewChat, setIsComposingNewChat] = useState(false);
  const [renamingConversationId, setRenamingConversationId] = useState<string | undefined>();
  const [renameDraft, setRenameDraft] = useState("");
  const [newChatModelValue, setNewChatModelValue] = useState("");
  const [forceScrollKey, setForceScrollKey] = useState(0);
  const [taskListSidebarOpen, setTaskListSidebarOpen] = useState(
    typeof window === "undefined"
      ? true
      : window.localStorage.getItem("tinya:tasklist-sidebar") !== "closed",
  );

  const bootstrap = useQuery({
    queryKey: ["bootstrap"],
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
      onConversationDeleted: (conversationId) => {
        removeConversation(conversationId);
      },
    }).then((fn) => {
      if (cancelled) { fn(); } else { unsubscribe = fn; }
    });
    return () => { cancelled = true; unsubscribe?.(); };
  }, [removeConversation, setActiveConversation, upsertConversation]);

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
  const activeMessageIds = useAppStore(
    useShallow((state) =>
      activeConversation?.id ? (state.messageIdsByConversationId[activeConversation.id] ?? []) : [],
    ),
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
          state.messageIdsByConversationId[activeConversation.id] ?? [],
          state.messagesById,
          activeTaskList,
        )
      : undefined,
  );

  useEffect(() => {
    if (!activeConversationId) return;
    if (!hasLoadedActiveMessages) {
      void commands.listMessages(activeConversationId).then((items) => setMessages(activeConversationId, items));
    }
    void commands.listRuns(activeConversationId).then((items) => setRuns(activeConversationId, items));
    void commands.listToolCalls(activeConversationId).then((items) => setToolCalls(activeConversationId, items));
    void commands.getTaskList(activeConversationId).then((taskList) => setTaskList(activeConversationId, taskList ?? undefined));
  }, [activeConversationId, hasLoadedActiveMessages, setMessages, setRuns, setTaskList, setToolCalls]);

  const updateConversation = useMutation({
    mutationFn: (payload: Partial<Conversation> & { id: string }) => commands.updateConversation(payload),
    onSuccess: (conversation) => upsertConversation(conversation),
  });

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
          .filter((model) => provider.modelStates?.[model] ?? true)
          .map((model) => ({ label: model, value: `${provider.id}:${model}`, model, providerId: provider.id, group: provider.label })),
      ),
    [enabledProviders],
  );
  const defaultModelValue = modelOptions[0]?.value ?? "";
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
  const canSend = draft.trim().length > 0 && !isCurrentStreaming && selectedModelId.length > 0;
  const isQuickConversation = activeConversation?.quickPanelMcpEnabled !== undefined;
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
      setNewChatModelValue(value);
    }
  };
  useEffect(() => {
    if (activeConversation || newChatModelValue || !defaultModelValue) return;
    setNewChatModelValue(defaultModelValue);
  }, [activeConversation, defaultModelValue, newChatModelValue]);
  const headerTitle = isComposingNewChat ? "新对话" : activeConversation?.title ?? "No conversation";
  const handleToggleQuickConversationMcp = () => {
    if (!activeConversation || activeConversation.quickPanelMcpEnabled === undefined) return;
    updateConversation.mutate({
      id: activeConversation.id,
      quickPanelMcpEnabled: !activeConversation.quickPanelMcpEnabled,
    });
  };

  const handleSelectConversation = (conversationId: string) => {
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
      return (
        <div
          key={conversation.id}
          role="button"
          tabIndex={0}
          title={conversation.title}
          className={cn(
            "group relative mb-1 w-full cursor-pointer rounded-lg border border-transparent px-3 py-2 text-left transition animate-rise-in",
            !isComposingNewChat && activeConversationId === conversation.id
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
            {approvals.length > 0 && (
              <button
                type="button"
                className="rounded-full bg-accent/15 px-2 py-0.5 text-[10px] font-medium text-accent"
                onClick={(event) => {
                  event.stopPropagation();
                  handleSelectConversation(conversation.id);
                }}
              >
                审批
              </button>
            )}
            <div className="relative ml-auto flex h-5 w-10 shrink-0 items-center justify-end text-xs text-muted-foreground">
              <span className="transition group-hover:opacity-0">{formatTime(conversation.createdAt)}</span>
              <div className="absolute right-0 flex items-center gap-1 opacity-0 transition group-hover:opacity-80">
                <button
                  type="button"
                  className="flex h-5 w-5 items-center justify-center transition hover:text-foreground"
                  onClick={(event) => handleStartRenameConversation(event, conversation)}
                  aria-label={`Rename ${sectionKey} conversation`}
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
                  aria-label={`Delete ${sectionKey} conversation`}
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
            <button
              className={cn(
                "group mb-3 w-full rounded-lg border border-transparent px-3 py-2 text-left transition",
                isComposingNewChat
                  ? "border-accent/35 bg-accent/[0.14] shadow-sm dark:bg-accent/[0.24]"
                  : "hover:bg-muted",
              )}
              onClick={() => {
                setIsComposingNewChat(true);
                setDraft("");
                setNewChatModelValue(defaultModelValue);
              }}
            >
              <div className="flex items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-2 truncate text-sm font-medium">
                  <MessageSquarePlus className="size-4" />
                  新对话
                </div>
              </div>
            </button>
            {standardConversations.length > 0 && (
              <>
                <div className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
                  会话
                </div>
                {renderConversationItems(standardConversations, "regular")}
              </>
            )}
            {quickConversations.length > 0 && (
              <>
                <div className="mb-2 mt-3 px-3 text-[11px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
                  快捷会话
                </div>
                {renderConversationItems(quickConversations, "quick")}
              </>
            )}
          </div>
          <div className="border-t p-3">
            <div className="flex items-center gap-2">
              <Button className="min-w-0 flex-1 justify-start" variant="ghost" onClick={() => setSettingsOpen(true)}>
                <Settings2 className="size-4" />
                Settings
              </Button>
              <Button
                className="size-8 shrink-0 rounded-xl"
                size="icon"
                variant="ghost"
                onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
                aria-label="Toggle theme"
              >
                {theme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
              </Button>
            </div>
          </div>
        </aside>

        <div className="flex min-h-0 flex-1">
        <section className="flex min-h-0 flex-1 flex-col">
          <header className="flex h-12 items-center justify-between border-b bg-transparent px-5">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-2">
                <Sparkles className="size-4 text-accent" />
                <h1 className="min-w-0 truncate text-base font-semibold">
                  <AnimatedTitle value={headerTitle} />
                </h1>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <Button
                className="hidden max-md:inline-flex"
                size="sm"
                onClick={() => {
                  setIsComposingNewChat(true);
                  setDraft("");
                  setNewChatModelValue(defaultModelValue);
                }}
              >
                <Plus className="size-4" />
                New
              </Button>
              <Button className="size-8 rounded-xl md:hidden" size="icon" variant="ghost" onClick={() => setSettingsOpen(true)}>
                <Settings2 className="size-4" />
              </Button>
            </div>
          </header>

          <ChatViewport
            conversationId={activeConversation?.id}
            itemIds={activeMessageIds}
            empty={<EmptyState onStart={(value) => setDraft(value)} />}
            forceScrollKey={forceScrollKey}
            renderItem={(messageId) => (
              <MainMessageBlock
                key={messageId}
                messageId={messageId}
                taskListAnchorId={activeTaskListAnchorId}
              />
            )}
          />

          <div className="border-t bg-transparent p-4">
            <div className="w-full">
              <div className="rounded-xl border bg-panel-strong/90 p-2 shadow-sm transition focus-within:shadow-glow">
                <textarea
                  value={draft}
                  onChange={(event) => setDraft(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing && canSend) {
                      event.preventDefault();
                      startChat.mutate(draft.trim());
                    }
                  }}
                  rows={3}
                  placeholder="Ask, plan, refactor, compare models..."
                  className="max-h-40 w-full resize-none bg-transparent px-2 py-2 text-sm outline-none placeholder:text-muted-foreground"
                />
                <div className="flex items-center justify-end gap-3 px-1 pb-1">
                  <div className="flex min-w-0 shrink-0 items-center gap-2">
                    {isQuickConversation && (
                      <button
                        type="button"
                        onClick={handleToggleQuickConversationMcp}
                        className={cn(
                          "inline-flex h-8 items-center gap-1.5 rounded-full border px-3 text-[11px] font-semibold transition",
                          activeConversation.quickPanelMcpEnabled
                            ? "border-accent/40 bg-accent/14 text-accent"
                            : "border-border/65 bg-panel-strong text-muted-foreground hover:text-foreground",
                        )}
                        title={activeConversation.quickPanelMcpEnabled ? "MCP 已开启" : "MCP 已关闭"}
                      >
                        <span
                          className={cn(
                            "size-1.5 rounded-full",
                            activeConversation.quickPanelMcpEnabled ? "bg-accent" : "bg-muted-foreground/55",
                          )}
                        />
                        {activeConversation.quickPanelMcpEnabled ? "MCP On" : "MCP Off"}
                      </button>
                    )}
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
                    {isCurrentStreaming && currentRunId ? (
                      <Button
                        size="sm"
                        variant="danger"
                        disabled={isCurrentStopping}
                        onClick={() => handleStopChat(currentRunId)}
                      >
                        <CircleStop className="size-4" />
                        {isCurrentStopping ? "Stopping..." : "Stop"}
                      </Button>
                    ) : (
                      <Button size="sm" variant="primary" disabled={!canSend} onClick={() => startChat.mutate(draft.trim())}>
                        <Send className="size-4" />
                        Send
                      </Button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>
        <div className="hidden lg:flex">
          <aside
            className={cn(
              "overflow-hidden border-l bg-transparent transition-[width,opacity] duration-200",
              taskListSidebarOpen ? "w-[280px] opacity-100" : "w-0 opacity-0",
            )}
          >
            <div className="flex h-full w-[280px] flex-col">
              <div className="flex h-12 items-center border-b px-4">
                <div className="text-sm font-semibold">Task List</div>
              </div>
              <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
                {activeTaskList ? (
                  <TaskListPanel taskList={activeTaskList} />
                ) : (
                  <div className="rounded-xl border border-dashed border-border/60 bg-muted/20 px-4 py-4 text-sm text-muted-foreground">
                    当前会话还没有任务清单。
                  </div>
                )}
              </div>
            </div>
          </aside>
          <aside className="flex w-14 shrink-0 flex-col items-center border-l bg-transparent py-3">
            <button
              type="button"
              className={cn(
                "relative flex size-8 items-center justify-center rounded-xl border transition",
                taskListSidebarOpen
                  ? "border-accent/30 bg-accent/12 text-accent shadow-sm"
                  : "border-transparent text-muted-foreground hover:bg-muted/60 hover:text-foreground",
              )}
              onClick={() => setTaskListSidebarOpen((value) => !value)}
              aria-label={taskListSidebarOpen ? "折叠 Task List" : "展开 Task List"}
              title={taskListSidebarOpen ? "折叠 Task List" : "展开 Task List"}
            >
              <ListTodo className="size-4" />
              {activeTaskList && (
                <span className="absolute right-1 top-1 size-1.5 rounded-full bg-accent" />
              )}
            </button>
          </aside>
        </div>
        </div>

      </div>
      <SettingsDialog open={settingsOpen} onOpenChange={setSettingsOpen}>
        <Inspector
          providers={providers}
          servers={mcpServers}
          onProviderSaved={(provider) => {
            upsertProvider(provider);
          }}
          onMcpServerSaved={(server) => upsertMcpServer(server)}
          onMcpServerDeleted={(serverId) => removeMcpServer(serverId)}
        />
      </SettingsDialog>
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
      <ToolApprovalDialog
        approval={activeConversation?.id ? approvalsByConversationId[activeConversation.id]?.[0] : undefined}
        onRespond={async (approved) => {
          const approval = activeConversation?.id ? approvalsByConversationId[activeConversation.id]?.[0] : undefined;
          if (!approval) return;
          await commands.respondMcpToolApproval(approval.approvalId, approved);
        }}
      />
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
        <h2 className="font-display text-4xl font-semibold tracking-tight">A quieter cockpit for noisy work.</h2>
        <p className="mx-auto mt-3 max-w-xl text-sm leading-6 text-muted-foreground">
          Start with a prompt, bind a provider per conversation, and keep model parameters close without turning the
          workspace into a settings maze.
        </p>
        <div className="mt-6 flex justify-center gap-2">
          {["Summarize my current plan", "Compare GPT, Claude, Gemini", "Plan an MCP server"].map((item) => (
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
  taskListAnchorId,
}: {
  messageId: string;
  taskListAnchorId?: string;
}) {
  const message = useAppStore((state) => state.messagesById[messageId]);
  const calls = useAppStore(
    useShallow((state) =>
      message?.runId
        ? (state.toolCallsByRunId[message.runId] ?? []).filter((toolCall) => toolCall.messageId === message.id)
        : [],
    ),
  );
  const taskList = useAppStore((state) =>
    taskListAnchorId === messageId && message
      ? withTaskItems(state.taskListByConversationId[message.conversationId])
      : undefined,
  );

  if (!message) return null;

  return (
    <>
      <MessageBubble message={message} />
      {message.role === "assistant" && calls.length > 0 && <ToolCallGroup calls={calls} />}
      {taskList && <TaskListCard taskList={taskList} />}
    </>
  );
});

function ToolCallGroup({ calls }: { calls: ToolCall[] }) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const toggle = (id: string) => setExpanded((prev) => ({ ...prev, [id]: !prev[id] }));
  return (
    <div className="rounded-xl border border-border/40 bg-muted/30 overflow-hidden animate-rise-in">
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-border/30 bg-muted/50">
        <Wrench className="size-3.5 text-muted-foreground" />
        <span className="text-xs font-medium text-muted-foreground">Tool Calls</span>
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

function getTaskListAnchorMessageId(
  messageIds: string[],
  messagesById: Record<string, Message>,
  taskList: TaskList,
) {
  for (let index = messageIds.length - 1; index >= 0; index -= 1) {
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

function TaskListCard({ taskList }: { taskList: TaskList }) {
  const [open, setOpen] = useState(false);
  const doneCount = taskList.items.filter((item) => item.status === "done").length;
  return (
    <div className="overflow-hidden rounded-lg border border-border/45 bg-panel/55 shadow-sm animate-rise-in">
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
            {item.status}
          </div>
        </div>
      ))}
    </div>
  );
}

function Inspector({
  providers,
  servers,
  onProviderSaved,
  onMcpServerSaved,
  onMcpServerDeleted,
}: {
  providers: ReturnType<typeof useAppStore.getState>["providers"];
  servers: ReturnType<typeof useAppStore.getState>["mcpServers"];
  onProviderSaved: (provider: ProviderConfig) => void;
  onMcpServerSaved: (server: McpServerConfig) => void;
  onMcpServerDeleted: (serverId: string) => void;
}) {
  const [activeSection, setActiveSection] = useState<"providers" | "mcp" | "appearance">("providers");
  const [providerDraft, setProviderDraft] = useState({
    id: undefined as string | undefined,
    secretRef: undefined as string | undefined,
    enabled: true,
    modelStates: {} as Record<string, boolean>,
    providerType: "openai" as ProviderType,
    label: "",
    baseUrl: "",
    modelIds: "",
    apiKey: "",
  });
  const [providerDialogOpen, setProviderDialogOpen] = useState(false);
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
  const sections = [
    { id: "providers" as const, label: "供应商配置", icon: Cloud },
    { id: "mcp" as const, label: "MCP 配置", icon: Server },
    { id: "appearance" as const, label: "外观", icon: BrainCircuit },
  ];
  const parsedModelIds = providerDraft.modelIds
    .split(/[\n,]/)
    .map((model) => model.trim())
    .filter(Boolean);
  const canSaveProvider = providerDraft.label.trim() && parsedModelIds.length > 0 && providerDraft.apiKey.trim();
  const saveProvider = async () => {
    if (!canSaveProvider) return;
    const provider: ProviderConfigPayload = {
      id: providerDraft.id ?? `provider_${crypto.randomUUID()}`,
      providerType: providerDraft.providerType,
      label: providerDraft.label.trim(),
      baseUrl: providerDraft.baseUrl.trim() || undefined,
      defaultModel: parsedModelIds[0],
      modelIds: parsedModelIds,
      modelStates: Object.fromEntries(parsedModelIds.map((modelId) => [modelId, providerDraft.modelStates[modelId] ?? true])),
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
      providerType: "openai",
      label: "",
      baseUrl: "",
      modelIds: "",
      apiKey: "",
    });
    setProviderDialogOpen(false);
  };
  const editProvider = (provider: ProviderConfig) => {
    setProviderDraft({
      id: provider.id,
      secretRef: provider.secretRef,
      enabled: provider.enabled,
      modelStates: provider.modelStates ?? {},
      providerType: provider.providerType,
      label: provider.label,
      baseUrl: provider.baseUrl ?? "",
      modelIds: (provider.modelIds?.length ? provider.modelIds : [provider.defaultModel]).join("\n"),
      apiKey: provider.apiKey ?? "",
    });
    setProviderDialogOpen(true);
  };
  const createProvider = () => {
    setProviderDraft({
      id: undefined,
      secretRef: undefined,
      enabled: true,
      modelStates: {},
      providerType: "openai",
      label: "",
      baseUrl: "",
      modelIds: "",
      apiKey: "",
    });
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
    });
    onProviderSaved(saved);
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
                onClick={() => setActiveSection(section.id)}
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
        {activeSection === "mcp" && (
          <SettingsPanel title="MCP 配置" description="管理全局启用的 MCP servers，工具会自动参与聊天。">
            <div className="flex justify-end">
              <Button size="sm" variant="primary" onClick={createMcpServer}>
                <Plus className="size-4" />
                添加 MCP Server
              </Button>
            </div>
            <div className="space-y-3">
              {servers.length === 0 ? (
                <div className="rounded-lg border bg-background/60 px-4 py-8 text-center text-sm text-muted-foreground">
                  还没有 MCP Server。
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
                            aria-label={collapsed ? "展开 MCP 配置" : "折叠 MCP 配置"}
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
                            {server.status}
                          </span>
                          <span className="rounded-full bg-muted px-2 py-0.5 text-[11px] text-muted-foreground">
                            {server.transport === "stdio" ? "stdio" : "HTTP"}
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
                        title={`Tools ${server.tools?.length ?? 0}`}
                        items={(server.tools ?? []).map((tool) => ({
                          key: tool.name,
                          label: tool.title || tool.name,
                          detail: tool.description,
                        }))}
                      />
                      <CapabilityList
                        icon={<FileText className="size-3.5" />}
                        title={`Resources ${server.resources?.length ?? 0}`}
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
                        title={`Prompts ${server.prompts?.length ?? 0}`}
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
          <SettingsPanel title="供应商配置" description="添加 OpenAI compatible 或其他供应商，配置 Base URL、Model ID 与 API Key。">
            <div className="flex justify-end">
              <Button size="sm" variant="primary" onClick={createProvider}>
                <Plus className="size-4" />
                添加供应商
              </Button>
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
                          {provider.baseUrl || "Default endpoint"}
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
                        const enabled = provider.modelStates?.[modelId] ?? true;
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
            <Dialog.Root open={providerDialogOpen} onOpenChange={setProviderDialogOpen}>
              <Dialog.Portal>
                <Dialog.Overlay className="fixed inset-0 z-[60] bg-black/35 backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in-0" />
                <Dialog.Content className="fixed left-1/2 top-1/2 z-[61] w-[min(680px,calc(100vw-48px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none data-[state=open]:animate-in data-[state=open]:fade-in-0 data-[state=open]:zoom-in-95">
                  <div className="mb-5 flex items-start justify-between gap-4">
                    <div>
                      <Dialog.Title className="text-base font-semibold">
                        {providerDraft.id ? "编辑供应商" : "添加供应商"}
                      </Dialog.Title>
                      <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                        多个 Model ID 可用换行或英文逗号分隔。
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
                        placeholder="My OpenAI"
                        onChange={(label) => setProviderDraft((draft) => ({ ...draft, label }))}
                      />
                    </div>
                    <TextField
                      label="Base URL"
                      value={providerDraft.baseUrl}
                      placeholder="https://api.openai.com/v1"
                      onChange={(baseUrl) => setProviderDraft((draft) => ({ ...draft, baseUrl }))}
                    />
                    <div className="grid grid-cols-2 gap-3">
                      <label className="block text-xs font-medium text-muted-foreground">
                        <span className="mb-2 block">Model IDs</span>
                        <textarea
                          value={providerDraft.modelIds}
                          placeholder={"deepseek/deepseek-v4-flash\ngpt-4.1-mini"}
                          onChange={(event) => setProviderDraft((draft) => ({ ...draft, modelIds: event.target.value }))}
                          rows={4}
                          className="w-full resize-none rounded-lg border bg-panel-strong px-3 py-2 text-sm text-foreground outline-none transition placeholder:text-muted-foreground focus:border-accent/40"
                        />
                      </label>
                      <TextField
                        label="API Key"
                        type="password"
                        value={providerDraft.apiKey}
                        placeholder="sk-..."
                        onChange={(apiKey) => setProviderDraft((draft) => ({ ...draft, apiKey }))}
                      />
                    </div>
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
      </section>
    </div>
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
              <Dialog.Title className="text-base font-semibold">{draft.id ? "编辑 MCP Server" : "添加 MCP Server"}</Dialog.Title>
              <Dialog.Description className="mt-1 text-xs text-muted-foreground">
                支持 stdio 与 Streamable HTTP；headers 必须是 JSON object。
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
                placeholder="Filesystem"
                onChange={(name) => onDraftChange((item) => ({ ...item, name }))}
              />
              <label className="block text-xs font-medium text-muted-foreground">
                <span className="mb-2 block">Transport</span>
                <Select
                  value={draft.transport}
                  onValueChange={(transport) =>
                    onDraftChange((item) => ({ ...item, transport: transport as McpServerConfig["transport"] }))
                  }
                  options={[
                    { label: "stdio", value: "stdio" },
                    { label: "Streamable HTTP", value: "streamableHttp" },
                  ]}
                />
              </label>
            </div>

            {draft.transport === "stdio" ? (
              <>
                <TextField
                  label="Command"
                  value={draft.command}
                  placeholder="npx"
                  onChange={(command) => onDraftChange((item) => ({ ...item, command }))}
                />
                <TextareaField
                  label="Args"
                  value={draft.args}
                  placeholder={"-y @modelcontextprotocol/server-filesystem /Users/fwgood/WebstormProjects/tinya"}
                  onChange={(args) => onDraftChange((item) => ({ ...item, args }))}
                />
                <TextareaField
                  label="Env"
                  value={draft.env}
                  placeholder="KEY=value"
                  onChange={(env) => onDraftChange((item) => ({ ...item, env }))}
                />
              </>
            ) : (
              <>
                <TextField
                  label="URL"
                  value={draft.url}
                  placeholder="http://127.0.0.1:3000/mcp"
                  onChange={(url) => onDraftChange((item) => ({ ...item, url }))}
                />
                <TextareaField
                  label="Headers JSON"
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

function ToolApprovalDialog({
  approval,
  onRespond,
}: {
  approval?: McpToolApprovalEvent;
  onRespond: (approved: boolean) => void | Promise<void>;
}) {
  return (
    <Dialog.Root open={!!approval}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[80] bg-black/45 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[81] w-[min(560px,calc(100vw-40px))] -translate-x-1/2 -translate-y-1/2 rounded-xl border bg-panel-strong p-5 shadow-2xl outline-none">
          <Dialog.Title className="text-base font-semibold">允许 MCP 工具调用？</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm text-muted-foreground">
            {approval?.serverName} / {approval?.toolName}
          </Dialog.Description>
          <div className="mt-3 rounded-lg bg-muted/45 p-3 text-xs text-muted-foreground">{approval?.reason}</div>
          <pre className="mt-3 max-h-48 overflow-auto rounded-lg bg-background/70 p-3 text-xs">
            {JSON.stringify(approval?.arguments ?? {}, null, 2)}
          </pre>
          <div className="mt-4 flex justify-end gap-2">
            <Button size="sm" variant="ghost" onClick={() => void onRespond(false)}>
              拒绝
            </Button>
            <Button size="sm" variant="primary" onClick={() => void onRespond(true)}>
              允许
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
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
          <Dialog.Title className="sr-only">Settings</Dialog.Title>
          <Dialog.Close asChild>
            <Button className="absolute right-3 top-3 z-10 size-8 rounded-xl" size="icon" variant="ghost" aria-label="Close settings">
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
}: {
  title: string;
  description: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mx-auto max-w-3xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
        <p className="mt-1 text-sm text-muted-foreground">{description}</p>
      </div>
      <div className="space-y-5">{children}</div>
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
