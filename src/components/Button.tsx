import { Slot } from "@radix-ui/react-slot";
import { type ButtonHTMLAttributes } from "react";
import { cn } from "../lib/cn";

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "ghost" | "quiet" | "danger";
  size?: "sm" | "md" | "icon";
  asChild?: boolean;
}

export function Button({ className, variant = "quiet", size = "md", asChild, ...props }: ButtonProps) {
  const Comp = asChild ? Slot : "button";
  return (
    <Comp
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-lg border border-transparent font-medium transition",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent disabled:pointer-events-none disabled:opacity-45",
        variant === "primary" && "bg-accent text-accent-foreground shadow-glow hover:brightness-105",
        variant === "ghost" && "hover:bg-muted/80",
        variant === "quiet" && "border-border/70 bg-panel-strong/70 hover:bg-muted",
        variant === "danger" && "bg-destructive text-white hover:brightness-105",
        size === "sm" && "h-8 px-3 text-xs",
        size === "md" && "h-10 px-4 text-sm",
        size === "icon" && "size-9",
        className,
      )}
      {...props}
    />
  );
}
