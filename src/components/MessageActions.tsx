import * as Tooltip from "@radix-ui/react-tooltip";
import { Activity, Copy, GitBranch, RotateCcw, Undo2 } from "lucide-react";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import { cn } from "../lib/cn";
import { normalizeCopiedText } from "../lib/clipboardText";
import type { Message } from "../lib/types";

type MessageAction = "copy" | "trace" | "retry" | "rollback" | "branch";

const ACTION_LABELS: Record<MessageAction, string> = {
  copy: "复制",
  trace: "复制 trace",
  retry: "重试",
  rollback: "回退",
  branch: "分支",
};

const ACTION_ICONS = {
  copy: Copy,
  trace: Activity,
  retry: RotateCcw,
  rollback: Undo2,
  branch: GitBranch,
};

export function MessageActions({
  message,
  content,
  actions,
  disabled,
  className,
  onRetry,
  onRollback,
  onBranch,
  onTrace,
}: {
  message: Message;
  content?: string;
  actions: MessageAction[];
  disabled?: boolean;
  className?: string;
  onRetry?: (message: Message) => void | Promise<void>;
  onRollback?: (message: Message) => void | Promise<void>;
  onBranch?: (message: Message) => void | Promise<void>;
  onTrace?: (message: Message) => void | Promise<void>;
}) {
  const text = normalizeCopiedText(content ?? message.content);
  const handleAction = async (action: MessageAction) => {
    if (action === "copy") {
      await writeText(text);
      return;
    }
    if (action === "trace") {
      await onTrace?.(message);
      return;
    }
    if (disabled) return;
    if (action === "retry") await onRetry?.(message);
    if (action === "rollback") await onRollback?.(message);
    if (action === "branch") await onBranch?.(message);
  };

  return (
    <div className={cn("flex", message.role === "user" && "justify-end")}>
      <div className={cn("flex max-w-[min(86%,42rem)] gap-1 px-1", message.role === "user" && "justify-end", className)}>
        <Tooltip.Provider delayDuration={180}>
          {actions.map((action) => {
            const Icon = ACTION_ICONS[action];
            const actionDisabled = action !== "copy" && action !== "trace" && disabled;
            return (
              <Tooltip.Root key={action}>
                <Tooltip.Trigger asChild>
                  <button
                    type="button"
                    disabled={actionDisabled}
                    onClick={() => void handleAction(action)}
                    className={cn(
                      "grid size-6 place-items-center rounded-md text-muted-foreground transition hover:bg-muted hover:text-foreground",
                      actionDisabled && "cursor-not-allowed opacity-40 hover:bg-transparent hover:text-muted-foreground",
                    )}
                    aria-label={ACTION_LABELS[action]}
                  >
                    <Icon className="size-3.5" />
                  </button>
                </Tooltip.Trigger>
                <Tooltip.Portal>
                  <Tooltip.Content
                    side="bottom"
                    sideOffset={6}
                    className="z-[90] rounded-md border border-border/70 bg-panel-strong px-2 py-1 text-[11px] text-foreground shadow-xl"
                  >
                    {ACTION_LABELS[action]}
                    <Tooltip.Arrow className="fill-panel-strong" />
                  </Tooltip.Content>
                </Tooltip.Portal>
              </Tooltip.Root>
            );
          })}
        </Tooltip.Provider>
      </div>
    </div>
  );
}
