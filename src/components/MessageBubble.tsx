import { memo, type ClipboardEvent } from "react";
import { XMarkdown } from "@ant-design/x-markdown";
import { cn } from "../lib/cn";
import { normalizeCopiedText } from "../lib/clipboardText";
import { useAppStore } from "../lib/store";
import type { Message } from "../lib/types";

export const MessageBubble = memo(function MessageBubble({ message, content }: { message: Message; content?: string }) {
  const theme = useAppStore((state) => state.theme);
  const displayContent = content ?? message.content;
  const isUser = message.role === "user";
  const isWaiting = message.status === "streaming" && displayContent.length === 0;
  const isCancelled = message.status === "cancelled";
  const isError = message.status === "error";
  const isAssistantStreaming = message.role === "assistant" && message.status === "streaming";
  const hasContent = displayContent.trim().length > 0 || isWaiting || isCancelled || isError;
  const handleCopy = (event: ClipboardEvent<HTMLElement>) => {
    const selectedText = window.getSelection()?.toString() ?? "";
    const normalized = normalizeCopiedText(selectedText || displayContent);
    if (!normalized) return;
    event.preventDefault();
    event.clipboardData.setData("text/plain", normalized);
  };

  return (
    <article className={cn("flex animate-rise-in", isUser && "justify-end")}>
      {hasContent && (
        <div
          onCopy={handleCopy}
          className={cn(
            "max-w-[min(86%,42rem)] rounded-lg border px-3 py-3 text-[13px] leading-5 shadow-sm",
            isWaiting && "inline-flex min-h-[46px] items-center gap-2",
            !isUser && "overflow-hidden",
            isUser
              ? "border-accent/15 bg-[hsl(var(--user-bubble))] text-[hsl(var(--user-bubble-foreground))]"
              : "border-border/55 bg-[hsl(var(--assistant-bubble))] text-foreground",
          )}
        >
          {isWaiting ? (
            <span className="flex h-2 items-center gap-1.5 leading-none">
              <span className="size-1.5 animate-caret rounded-full bg-accent/80 [animation-delay:-0.2s]" />
              <span className="size-1.5 animate-caret rounded-full bg-accent/80 [animation-delay:-0.1s]" />
              <span className="size-1.5 animate-caret rounded-full bg-accent/80" />
            </span>
          ) : isCancelled && displayContent.trim().length === 0 ? (
            <span className="text-muted-foreground">生成已停止。</span>
          ) : isError && displayContent.trim().length === 0 ? (
            <span className="text-destructive">{message.error || "请求失败。"}</span>
          ) : message.role === "assistant" ? (
            <XMarkdown
              className={cn("assistant-markdown", theme === "dark" ? "x-markdown-dark" : "x-markdown-light")}
              content={displayContent}
              streaming={{
                hasNextChunk: isAssistantStreaming,
                enableAnimation: isAssistantStreaming,
                animationConfig: { fadeDuration: 400 },
              }}
              openLinksInNewTab
            />
          ) : (
            <span className="whitespace-pre-wrap break-words">{displayContent}</span>
          )}
          {((isCancelled && displayContent.trim().length > 0) ||
            (message.error && !isCancelled && message.error !== displayContent)) && (
            <div className={cn("mt-2 text-xs", isCancelled ? "text-muted-foreground" : "text-destructive")}>
              {isCancelled ? "生成已停止。" : message.error}
            </div>
          )}
        </div>
      )}
    </article>
  );
});
