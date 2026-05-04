import { ArrowDownIcon } from "lucide-react";
import { type ReactNode, useEffect, useRef } from "react";
import { StickToBottom, useStickToBottomContext } from "use-stick-to-bottom";
import { Button } from "./Button";
import { cn } from "../lib/cn";

function ForceScrollToBottom({
  forceScrollKey,
  hasItems,
}: {
  forceScrollKey?: string | number;
  hasItems: boolean;
}) {
  const { scrollToBottom } = useStickToBottomContext();
  const lastForceScrollKey = useRef(forceScrollKey);

  useEffect(() => {
    if (!hasItems || lastForceScrollKey.current === forceScrollKey) return;
    lastForceScrollKey.current = forceScrollKey;
    void scrollToBottom({ animation: "smooth", ignoreEscapes: true });
  }, [forceScrollKey, hasItems, scrollToBottom]);

  return null;
}

function ScrollToBottomButton({ size = "default" }: { size?: "default" | "compact" }) {
  const { isAtBottom, scrollToBottom } = useStickToBottomContext();

  return (
    <Button
      aria-hidden={isAtBottom}
      className={cn(
        "absolute left-1/2 z-10 -translate-x-1/2 rounded-full border border-accent/20 bg-panel-strong text-accent shadow-[0_10px_24px_hsl(var(--accent)/0.12)] transition-all duration-200 ease-out hover:bg-panel",
        isAtBottom
          ? "pointer-events-none translate-y-2 scale-95 opacity-0"
          : "translate-y-0 scale-100 opacity-100",
        size === "compact" ? "bottom-3 size-8" : "bottom-4",
      )}
      onClick={() => void scrollToBottom({ animation: "smooth" })}
      size="icon"
      tabIndex={isAtBottom ? -1 : undefined}
      type="button"
      variant="quiet"
    >
      <ArrowDownIcon className={size === "compact" ? "size-3.5" : "size-4"} />
    </Button>
  );
}

export function ChatViewport({
  conversationId,
  itemIds,
  empty,
  renderItem,
  className,
  contentClassName,
  downButtonSize = "default",
  forceScrollKey,
}: {
  conversationId?: string;
  itemIds: string[];
  empty: ReactNode;
  renderItem: (id: string) => ReactNode;
  className?: string;
  contentClassName?: string;
  downButtonSize?: "default" | "compact";
  forceScrollKey?: string | number;
}) {
  const hasItems = itemIds.length > 0;

  return (
    <StickToBottom
      key={conversationId ?? "empty"}
      className={cn("relative min-h-0 flex-1 overflow-hidden", className)}
      initial="instant"
      resize="smooth"
      role="log"
    >
      <StickToBottom.Content
        scrollClassName="h-full"
        className={cn(
          "flex min-h-full flex-col",
          hasItems ? "p-4" : "p-0",
          contentClassName,
        )}
      >
        {hasItems ? (
          <div className="flex min-h-full flex-col gap-3">
            {itemIds.map((id) => (
              <div key={id} className="flex shrink-0 flex-col gap-3 empty:hidden">
                {renderItem(id)}
              </div>
            ))}
          </div>
        ) : (
          empty
        )}
      </StickToBottom.Content>
      <ForceScrollToBottom forceScrollKey={forceScrollKey} hasItems={hasItems} />
      {hasItems && <ScrollToBottomButton size={downButtonSize} />}
    </StickToBottom>
  );
}
