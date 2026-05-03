import { memo } from "react";
import { XMarkdown } from "@ant-design/x-markdown";
import { MarkdownStreamingTail } from "./MarkdownStreamingTail";
import { cn } from "../lib/cn";
import type { Message } from "../lib/types";

export const MessageBubble = memo(function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";
  const isWaiting = message.status === "streaming" && message.content.length === 0;
  const isCancelled = message.status === "cancelled";
  const isError = message.status === "error";
  const isAssistantStreaming = message.role === "assistant" && message.status === "streaming";
  const hasContent = message.content.trim().length > 0 || isWaiting || isCancelled || isError;

  return (
    <article className={cn("flex animate-rise-in", isUser && "justify-end")}>
      {hasContent && (
        <div
          className={cn(
            "max-w-[min(86%,42rem)] rounded-lg border px-3 py-3 text-[13px] leading-5 shadow-sm",
            isWaiting && "inline-flex items-center gap-2 py-2.5",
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
          ) : isCancelled && message.content.trim().length === 0 ? (
            <span className="text-muted-foreground">Generation stopped.</span>
          ) : isError && message.content.trim().length === 0 ? (
            <span className="text-destructive">{message.error || "Request failed."}</span>
          ) : message.role === "assistant" ? (
            <XMarkdown
              className="assistant-markdown text-[13px]"
              content={message.content}
              streaming={{
                hasNextChunk: isAssistantStreaming,
                tail: isAssistantStreaming ? { component: MarkdownStreamingTail } : false,
              }}
              openLinksInNewTab
            />
          ) : (
            <span className="whitespace-pre-wrap break-words">{message.content}</span>
          )}
          {((isCancelled && message.content.trim().length > 0) || (message.error && !isError && !isCancelled)) && (
            <div className={cn("mt-2 text-xs", isCancelled ? "text-muted-foreground" : "text-destructive")}>
              {isCancelled ? "Generation stopped." : message.error}
            </div>
          )}
        </div>
      )}
    </article>
  );
});
