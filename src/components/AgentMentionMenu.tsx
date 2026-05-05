import { Bot, Check } from "lucide-react";
import { cn } from "../lib/cn";
import type { AgentDefinition } from "../lib/types";

export function AgentMentionMenu({
  agents,
  activeIndex,
  onSelect,
}: {
  agents: AgentDefinition[];
  activeIndex: number;
  onSelect: (agent: AgentDefinition) => void;
}) {
  if (agents.length === 0) return null;

  return (
    <div className="absolute bottom-[calc(100%+8px)] left-3 z-50 flex max-h-72 w-[min(300px,calc(100vw-64px))] flex-col gap-1 overflow-y-auto rounded-2xl border border-border/70 bg-panel-strong p-2 shadow-2xl">
      {agents.map((agent, index) => (
        <button
          key={agent.id}
          type="button"
          className={cn(
            "flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition",
            index === activeIndex ? "bg-muted text-foreground" : "text-muted-foreground hover:bg-muted/70 hover:text-foreground",
          )}
          onMouseDown={(event) => {
            event.preventDefault();
            onSelect(agent);
          }}
        >
          <Bot className="size-4 shrink-0" />
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium">@{agent.name}</div>
            {agent.description && <div className="truncate text-[11px] text-muted-foreground">{agent.description}</div>}
          </div>
          {index === activeIndex && <Check className="size-4 shrink-0 text-accent" />}
        </button>
      ))}
    </div>
  );
}
