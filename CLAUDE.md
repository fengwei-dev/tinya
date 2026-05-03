# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Tinya is a local-first multi-provider LLM workbench — a Tauri 2 desktop app with a React 19 frontend and Rust backend. It supports OpenAI, Anthropic, Gemini, and OpenRouter providers, with Model Context Protocol (MCP) server integration.

## Commands

```bash
# Development (frontend only, no Rust backend)
npm run dev

# Development (full Tauri app with Rust backend)
npm run tauri:dev

# Type-check and build frontend
npm run build

# Build the Tauri app for production
npm run tauri build
```

There are no tests configured in this project currently.

## Architecture

**Two-layer architecture:**
- **Frontend** (`src/`): React 19 + TypeScript + Tailwind CSS, running in a webview via Vite (port 1420)
- **Backend** (`src-tauri/`): Rust library (`tinya_lib`) compiled as staticlib/cdylib/rlib, exposing Tauri commands and events

**Frontend ↔ Backend communication:**
- **Commands** (request/response): `invoke()` calls from `src/lib/tauri.ts` → Rust Tauri command handlers in `src-tauri/src/lib.rs`
- **Events** (push/streaming): Rust emits events (`chat://chunk`, `chat://done`, `chat://error`, `mcp://*`) that the frontend subscribes to via `listen()`. Streaming chat responses use this pattern.

**Frontend state management:**
- **Zustand** (`src/lib/store.ts`): Global app state — theme, conversations, messages, providers, MCP servers/profiles, active stream tracking
- **React Query** (`@tanstack/react-query`): Data fetching and caching for Tauri commands

**Key type definitions** live in `src/lib/types.ts` — `ProviderConfig`, `Conversation`, `Message`, `McpServerConfig`, `McpProfile`, and streaming event types.

## Source Layout

```
src/
  App.tsx              # Main application component (single-page, no router)
  main.tsx             # Entry point with QueryClientProvider
  components/          # Reusable UI components (Button, Select)
  lib/
    cn.ts              # Tailwind class merge utility (clsx + tailwind-merge)
    store.ts           # Zustand store (useAppStore)
    tauri.ts           # All Tauri command wrappers and event subscriptions
    types.ts           # Shared TypeScript interfaces
  styles/globals.css   # CSS variables for theming (light/dark)

src-tauri/
  src/
    main.rs            # Entry point → tinya_lib::run()
    lib.rs             # All backend logic (commands, LLM provider clients, MCP, streaming)
  Cargo.toml           # Rust dependencies
  capabilities/        # Tauri security permissions
```

## Key Patterns

- **Streaming chat**: Frontend calls `chat_stream_start`, receives `streamId`. Rust emits `chat://chunk` events with deltas that are appended via `appendDelta` in the Zustand store. Stream ends with `chat://done` or `chat://error`.
- **MCP tool approval flow**: Rust emits `mcp://tool-approval-requested` → frontend shows approval UI → calls `mcp_tool_approval_respond` with approved/denied.
- **Tauri commands** in `src/lib/tauri.ts` follow snake_case naming matching the Rust command names (e.g., `provider_list_configs`, `conversation_create`).
- **Styling**: Tailwind with CSS variables for theming. Dark mode toggled via class strategy. Custom fonts: Fraunces (display), Geist (sans), JetBrains Mono (mono).

## Chat Message Layout

- Main and quick chat message areas must use the shared `ChatViewport` component. Do not recreate viewport scrolling structure in `App.tsx` or `QuickPanelApp.tsx`.
- Message data must stay chronological in the store, database, and backend events. Do not reverse message order outside the React render layer.
- `ChatViewport` directly uses `use-stick-to-bottom` for scroll locking.
- Do not add custom `scrollTop`, `ResizeObserver`, requestAnimationFrame, or reverse-flex scrolling logic around chat messages in `App.tsx` or `QuickPanelApp.tsx`.
- Attach assistant-adjacent UI such as ToolCall cards, TaskList cards, approvals, or future status cards inside the same message block in the normal inner message container. Do not insert those cards as independent siblings in the reversed viewport.
- Empty states are rendered through `ChatViewport`.
