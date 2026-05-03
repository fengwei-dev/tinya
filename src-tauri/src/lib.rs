use std::{
    borrow::Cow,
    collections::HashMap,
    fs::{self, OpenOptions},
    future::Future,
    io::Write,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use chrono::Utc;
use futures_util::{future::BoxFuture, FutureExt, StreamExt};
use http::{HeaderName, HeaderValue};
use rig::{
    agent::{HookAction, MultiTurnStreamItem, PromptHook, ToolCallHookAction},
    client::completion::CompletionClient,
    completion::{CompletionModel, Prompt, ToolDefinition},
    message::Message as RigMessage,
    providers::openai,
    streaming::StreamingChat,
    tool::{server::ToolServer, ToolDyn, ToolError},
};
use rmcp::{
    model::{CallToolRequestParams, GetPromptRequestParams, JsonObject, ReadResourceRequestParams},
    service::RunningService,
    transport::{
        streamable_http_client::StreamableHttpClientTransportConfig, ConfigureCommandExt,
        StreamableHttpClientTransport, TokioChildProcess,
    },
    RoleClient, ServiceExt,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::async_runtime::JoinHandle;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{MouseButton, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, ShortcutState};
use tokio::sync::{oneshot, Mutex};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProviderConfig {
    id: String,
    provider_type: String,
    label: String,
    base_url: Option<String>,
    default_model: String,
    #[serde(default)]
    model_ids: Vec<String>,
    #[serde(default)]
    model_states: HashMap<String, bool>,
    enabled: bool,
    secret_ref: String,
    #[serde(default)]
    api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProviderConfigPayload {
    id: String,
    provider_type: String,
    label: String,
    base_url: Option<String>,
    default_model: String,
    #[serde(default)]
    model_ids: Vec<String>,
    #[serde(default)]
    model_states: HashMap<String, bool>,
    enabled: bool,
    secret_ref: String,
    api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Conversation {
    id: String,
    title: String,
    created_at: String,
    updated_at: String,
    system_prompt: Option<String>,
    provider_id: String,
    model_id: String,
    temperature: f32,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    mcp_profile_id: Option<String>,
    quick_panel_mcp_enabled: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConversationPayload {
    id: Option<String>,
    title: Option<String>,
    system_prompt: Option<String>,
    provider_id: Option<String>,
    model_id: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    mcp_profile_id: Option<String>,
    quick_panel_mcp_enabled: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Message {
    id: String,
    conversation_id: String,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    sequence: i64,
    role: String,
    content: String,
    status: String,
    provider_id: String,
    model_id: String,
    token_usage: Option<u32>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChatRun {
    id: String,
    conversation_id: String,
    status: String,
    current_assistant_message_id: Option<String>,
    created_at: String,
    updated_at: String,
    cancelled_at: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolCall {
    id: String,
    run_id: String,
    conversation_id: String,
    message_id: String,
    server_id: String,
    server_name: String,
    tool_name: String,
    status: String,
    arguments: Value,
    result: Option<String>,
    error: Option<String>,
    approval_id: Option<String>,
    approval_status: Option<String>,
    created_at: String,
    updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskItem {
    id: String,
    task_list_id: String,
    conversation_id: String,
    content: String,
    status: String,
    position: i64,
    created_at: String,
    updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskList {
    id: String,
    conversation_id: String,
    title: Option<String>,
    status: String,
    last_run_id: String,
    created_at: String,
    updated_at: String,
    items: Vec<TaskItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpServerConfig {
    id: String,
    name: String,
    transport: String,
    #[serde(default)]
    command: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: Vec<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    headers: HashMap<String, String>,
    enabled: bool,
    status: String,
    #[serde(default)]
    last_error: Option<String>,
    #[serde(default)]
    tools: Vec<McpToolSummary>,
    #[serde(default)]
    resources: Vec<McpResourceSummary>,
    #[serde(default)]
    prompts: Vec<McpPromptSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpToolSummary {
    name: String,
    title: Option<String>,
    description: Option<String>,
    input_schema: Value,
    read_only_hint: Option<bool>,
    destructive_hint: Option<bool>,
    open_world_hint: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpResourceSummary {
    uri: String,
    name: String,
    title: Option<String>,
    description: Option<String>,
    mime_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpPromptSummary {
    name: String,
    title: Option<String>,
    description: Option<String>,
    arguments: Vec<McpPromptArgumentSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpPromptArgumentSummary {
    name: String,
    description: Option<String>,
    required: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpProfile {
    id: String,
    name: String,
    server_ids: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChatStartPayload {
    conversation_id: String,
    content: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatStartResult {
    stream_id: String,
    run: ChatRun,
    user_message: Message,
    assistant_message: Message,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChatRunStartResult {
    run: ChatRun,
    user_message: Message,
    assistant_message: Message,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AppRunEvent {
    event_type: String,
    conversation_id: String,
    run_id: String,
    message_id: Option<String>,
    tool_call_id: Option<String>,
    delta: Option<String>,
    message: Option<Message>,
    run: Option<ChatRun>,
    tool_call: Option<ToolCall>,
    task_list: Option<TaskList>,
    approval: Option<McpToolApprovalEvent>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpToolApprovalPayload {
    approval_id: String,
    approved: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ShowMainWindowPayload {
    conversation_id: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct McpToolApprovalEvent {
    approval_id: String,
    run_id: String,
    conversation_id: String,
    message_id: String,
    tool_call_id: String,
    server_id: String,
    server_name: String,
    tool_name: String,
    arguments: Value,
    reason: String,
}

#[derive(Clone)]
struct McpRuntimeTool {
    server_id: String,
    server_name: String,
    tool_name: String,
    summary: McpToolSummary,
}

type McpClient = RunningService<RoleClient, ()>;
const TRAY_ID: &str = "main-tray";
const MENU_SHOW_MAIN: &str = "tray:show-main";
const MENU_QUIT: &str = "tray:quit";
const MENU_RECENT_PREFIX: &str = "tray:recent:";

struct McpClientEntry {
    client: Arc<Mutex<McpClient>>,
}

#[derive(Debug, Clone)]
struct RunContext {
    run_id: String,
    conversation_id: String,
    assistant_message_id: String,
    provider_id: String,
    model_id: String,
}

#[derive(Clone)]
struct RunContextSnapshot {
    run_id: String,
    conversation_id: String,
    provider_id: String,
    model_id: String,
    conversation_title: String,
}

#[derive(Clone, Default)]
struct RigHookState {
    current_assistant_message_id: String,
    current_assistant_has_text: bool,
    current_turn_closed_for_tools: bool,
    needs_followup_message: bool,
    tool_calls_by_internal_id: HashMap<String, ToolCall>,
}

#[derive(Clone)]
struct RigRunHook {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
    hook_state: Arc<Mutex<RigHookState>>,
    tools: Vec<McpRuntimeTool>,
}

#[derive(Clone)]
struct McpRigTool {
    state: AppState,
    ctx: RunContextSnapshot,
    exposed_name: String,
    tool: McpRuntimeTool,
}

#[derive(Clone)]
struct TaskListRigTool {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskListToolInput {
    title: Option<String>,
    items: Vec<TaskListToolItemInput>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskListToolItemInput {
    id: Option<String>,
    content: String,
    status: String,
    position: i64,
}

#[derive(Default)]
struct AppStateInner {
    providers: Vec<ProviderConfig>,
    conversations: Vec<Conversation>,
    messages: HashMap<String, Vec<Message>>,
    runs: HashMap<String, ChatRun>,
    tool_calls: HashMap<String, Vec<ToolCall>>,
    task_lists_by_conversation_id: HashMap<String, TaskList>,
    mcp_servers: Vec<McpServerConfig>,
    mcp_profiles: Vec<McpProfile>,
    mcp_clients: HashMap<String, McpClientEntry>,
    mcp_tool_approvals: HashMap<String, oneshot::Sender<bool>>,
    active_runs: HashMap<String, JoinHandle<()>>,
    db_path: PathBuf,
    log_path: PathBuf,
}

type AppState = Arc<Mutex<AppStateInner>>;

const NEW_CONVERSATION_TITLE: &str = "新会话";

fn now() -> String {
    Utc::now().to_rfc3339()
}

fn id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn provider_store_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Failed to resolve app data directory: {error}"))?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("Failed to create app data directory: {error}"))?;
    Ok(dir.join("providers.json"))
}

fn mcp_store_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Failed to resolve app data directory: {error}"))?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("Failed to create app data directory: {error}"))?;
    Ok(dir.join("mcp_servers.json"))
}

fn database_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Failed to resolve app data directory: {error}"))?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("Failed to create app data directory: {error}"))?;
    Ok(dir.join("tinya.sqlite3"))
}

fn diagnostic_log_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Failed to resolve app data directory: {error}"))?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("Failed to create app data directory: {error}"))?;
    Ok(dir.join("run-debug.jsonl"))
}

fn preview(input: &str, max_chars: usize) -> String {
    let mut output = input.chars().take(max_chars).collect::<String>();
    if input.chars().count() > max_chars {
        output.push_str("...");
    }
    output
}

fn write_debug_log(path: &PathBuf, event: &str, payload: Value) {
    if path.as_os_str().is_empty() {
        return;
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let record = json!({
        "ts": now(),
        "event": event,
        "payload": payload,
    });
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{record}");
    }
}

fn write_app_debug_log(app: &AppHandle, event: &str, payload: Value) {
    if let Ok(path) = diagnostic_log_path(app) {
        write_debug_log(&path, event, payload);
    }
}

fn open_database(path: &PathBuf) -> Result<Connection, String> {
    Connection::open(path).map_err(|error| format!("Failed to open database: {error}"))
}

fn init_database(path: &PathBuf) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode = WAL;
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            system_prompt TEXT,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            temperature REAL NOT NULL,
            top_p REAL,
            max_tokens INTEGER,
            mcp_profile_id TEXT,
            quick_panel_mcp_enabled INTEGER
        );

        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            run_id TEXT,
            sequence INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            status TEXT NOT NULL,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            token_usage INTEGER,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_messages_conversation_sequence
            ON messages(conversation_id, sequence);

        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL,
            status TEXT NOT NULL,
            current_assistant_message_id TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            cancelled_at TEXT,
            error TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_runs_conversation
            ON runs(conversation_id, created_at);

        CREATE TABLE IF NOT EXISTS tool_calls (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            server_id TEXT NOT NULL,
            server_name TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            status TEXT NOT NULL,
            arguments TEXT NOT NULL,
            result TEXT,
            error TEXT,
            approval_id TEXT,
            approval_status TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_tool_calls_conversation
            ON tool_calls(conversation_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_tool_calls_run
            ON tool_calls(run_id, created_at);

        CREATE TABLE IF NOT EXISTS task_lists (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL UNIQUE,
            title TEXT,
            status TEXT NOT NULL,
            last_run_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_task_lists_conversation
            ON task_lists(conversation_id, updated_at);

        CREATE TABLE IF NOT EXISTS task_items (
            id TEXT PRIMARY KEY,
            task_list_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            content TEXT NOT NULL,
            status TEXT NOT NULL,
            position INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_task_items_task_list
            ON task_items(task_list_id, position);
        "#,
    )
    .map_err(|error| format!("Failed to initialize database: {error}"))?;
    match conn.execute(
        "ALTER TABLE conversations ADD COLUMN quick_panel_mcp_enabled INTEGER",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate conversations table: {error}")),
    }
    Ok(())
}

fn row_to_conversation(row: &rusqlite::Row<'_>) -> rusqlite::Result<Conversation> {
    Ok(Conversation {
        id: row.get("id")?,
        title: row.get("title")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        system_prompt: row.get("system_prompt")?,
        provider_id: row.get("provider_id")?,
        model_id: row.get("model_id")?,
        temperature: row.get::<_, f64>("temperature")? as f32,
        top_p: row
            .get::<_, Option<f64>>("top_p")?
            .map(|value| value as f32),
        max_tokens: row
            .get::<_, Option<i64>>("max_tokens")?
            .and_then(|value| u32::try_from(value).ok()),
        mcp_profile_id: row.get("mcp_profile_id")?,
        quick_panel_mcp_enabled: row
            .get::<_, Option<i64>>("quick_panel_mcp_enabled")?
            .map(|value| value != 0),
    })
}

fn row_to_message(row: &rusqlite::Row<'_>) -> rusqlite::Result<Message> {
    Ok(Message {
        id: row.get("id")?,
        conversation_id: row.get("conversation_id")?,
        run_id: row.get("run_id")?,
        sequence: row.get("sequence")?,
        role: row.get("role")?,
        content: row.get("content")?,
        status: row.get("status")?,
        provider_id: row.get("provider_id")?,
        model_id: row.get("model_id")?,
        token_usage: row
            .get::<_, Option<i64>>("token_usage")?
            .and_then(|value| u32::try_from(value).ok()),
        error: row.get("error")?,
    })
}

fn row_to_run(row: &rusqlite::Row<'_>) -> rusqlite::Result<ChatRun> {
    Ok(ChatRun {
        id: row.get("id")?,
        conversation_id: row.get("conversation_id")?,
        status: row.get("status")?,
        current_assistant_message_id: row.get("current_assistant_message_id")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        cancelled_at: row.get("cancelled_at")?,
        error: row.get("error")?,
    })
}

fn row_to_tool_call(row: &rusqlite::Row<'_>) -> rusqlite::Result<ToolCall> {
    let arguments: String = row.get("arguments")?;
    Ok(ToolCall {
        id: row.get("id")?,
        run_id: row.get("run_id")?,
        conversation_id: row.get("conversation_id")?,
        message_id: row.get("message_id")?,
        server_id: row.get("server_id")?,
        server_name: row.get("server_name")?,
        tool_name: row.get("tool_name")?,
        status: row.get("status")?,
        arguments: serde_json::from_str(&arguments).unwrap_or_else(|_| json!({})),
        result: row.get("result")?,
        error: row.get("error")?,
        approval_id: row.get("approval_id")?,
        approval_status: row.get("approval_status")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_task_item(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskItem> {
    Ok(TaskItem {
        id: row.get("id")?,
        task_list_id: row.get("task_list_id")?,
        conversation_id: row.get("conversation_id")?,
        content: row.get("content")?,
        status: row.get("status")?,
        position: row.get("position")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_task_list_base(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<(String, String, Option<String>, String, String, String, String)> {
    Ok((
        row.get("id")?,
        row.get("conversation_id")?,
        row.get("title")?,
        row.get("status")?,
        row.get("last_run_id")?,
        row.get("created_at")?,
        row.get("updated_at")?,
    ))
}

fn insert_conversation_db(path: &PathBuf, conversation: &Conversation) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO conversations
        (id, title, created_at, updated_at, system_prompt, provider_id, model_id, temperature, top_p, max_tokens, mcp_profile_id, quick_panel_mcp_enabled)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
        "#,
        params![
            conversation.id,
            conversation.title,
            conversation.created_at,
            conversation.updated_at,
            conversation.system_prompt,
            conversation.provider_id,
            conversation.model_id,
            conversation.temperature,
            conversation.top_p,
            conversation.max_tokens.map(i64::from),
            conversation.mcp_profile_id,
            conversation.quick_panel_mcp_enabled.map(i64::from),
        ],
    )
    .map_err(|error| format!("Failed to save conversation: {error}"))?;
    Ok(())
}

fn insert_message_db(path: &PathBuf, message: &Message) -> Result<(), String> {
    let conn = open_database(path)?;
    let timestamp = now();
    conn.execute(
        r#"
        INSERT OR REPLACE INTO messages
        (id, conversation_id, run_id, sequence, role, content, status, provider_id, model_id, token_usage, error, created_at, updated_at)
        VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11,
            COALESCE((SELECT created_at FROM messages WHERE id = ?1), ?12),
            ?12
        )
        "#,
        params![
            message.id,
            message.conversation_id,
            message.run_id,
            message.sequence,
            message.role,
            message.content,
            message.status,
            message.provider_id,
            message.model_id,
            message.token_usage.map(i64::from),
            message.error,
            timestamp,
        ],
    )
    .map_err(|error| format!("Failed to save message: {error}"))?;
    Ok(())
}

fn insert_run_db(path: &PathBuf, run: &ChatRun) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO runs
        (id, conversation_id, status, current_assistant_message_id, created_at, updated_at, cancelled_at, error)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
        "#,
        params![
            run.id,
            run.conversation_id,
            run.status,
            run.current_assistant_message_id,
            run.created_at,
            run.updated_at,
            run.cancelled_at,
            run.error,
        ],
    )
    .map_err(|error| format!("Failed to save run: {error}"))?;
    Ok(())
}

fn insert_tool_call_db(path: &PathBuf, tool_call: &ToolCall) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO tool_calls
        (id, run_id, conversation_id, message_id, server_id, server_name, tool_name, status,
         arguments, result, error, approval_id, approval_status, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
        "#,
        params![
            tool_call.id,
            tool_call.run_id,
            tool_call.conversation_id,
            tool_call.message_id,
            tool_call.server_id,
            tool_call.server_name,
            tool_call.tool_name,
            tool_call.status,
            serde_json::to_string(&tool_call.arguments).unwrap_or_else(|_| "{}".into()),
            tool_call.result,
            tool_call.error,
            tool_call.approval_id,
            tool_call.approval_status,
            tool_call.created_at,
            tool_call.updated_at,
        ],
    )
    .map_err(|error| format!("Failed to save tool call: {error}"))?;
    Ok(())
}

fn insert_task_list_db(path: &PathBuf, task_list: &TaskList) -> Result<(), String> {
    let mut conn = open_database(path)?;
    let tx = conn
        .transaction()
        .map_err(|error| format!("Failed to start task list transaction: {error}"))?;
    tx.execute(
        r#"
        INSERT OR REPLACE INTO task_lists
        (id, conversation_id, title, status, last_run_id, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        "#,
        params![
            task_list.id,
            task_list.conversation_id,
            task_list.title,
            task_list.status,
            task_list.last_run_id,
            task_list.created_at,
            task_list.updated_at,
        ],
    )
    .map_err(|error| format!("Failed to save task list: {error}"))?;
    tx.execute(
        "DELETE FROM task_items WHERE task_list_id = ?1",
        params![task_list.id],
    )
    .map_err(|error| format!("Failed to clear task list items: {error}"))?;
    for item in &task_list.items {
        tx.execute(
            r#"
            INSERT INTO task_items
            (id, task_list_id, conversation_id, content, status, position, created_at, updated_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                item.id,
                item.task_list_id,
                item.conversation_id,
                item.content,
                item.status,
                item.position,
                item.created_at,
                item.updated_at,
            ],
        )
        .map_err(|error| format!("Failed to save task item: {error}"))?;
    }
    tx.commit()
        .map_err(|error| format!("Failed to commit task list transaction: {error}"))?;
    Ok(())
}

fn load_conversations_db(path: &PathBuf) -> Result<Vec<Conversation>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM conversations ORDER BY created_at DESC")
        .map_err(|error| format!("Failed to prepare conversation query: {error}"))?;
    let rows = stmt
        .query_map([], row_to_conversation)
        .map_err(|error| format!("Failed to query conversations: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read conversations: {error}"))
}

fn load_messages_db(path: &PathBuf, conversation_id: &str) -> Result<Vec<Message>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM messages WHERE conversation_id = ?1 ORDER BY sequence ASC")
        .map_err(|error| format!("Failed to prepare message query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_message)
        .map_err(|error| format!("Failed to query messages: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read messages: {error}"))
}

fn load_runs_db(path: &PathBuf, conversation_id: &str) -> Result<Vec<ChatRun>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM runs WHERE conversation_id = ?1 ORDER BY created_at ASC")
        .map_err(|error| format!("Failed to prepare run query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_run)
        .map_err(|error| format!("Failed to query runs: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read runs: {error}"))
}

fn load_tool_calls_db(path: &PathBuf, conversation_id: &str) -> Result<Vec<ToolCall>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM tool_calls WHERE conversation_id = ?1 ORDER BY created_at ASC")
        .map_err(|error| format!("Failed to prepare tool call query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_tool_call)
        .map_err(|error| format!("Failed to query tool calls: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read tool calls: {error}"))
}

fn load_task_items_db(path: &PathBuf, task_list_id: &str) -> Result<Vec<TaskItem>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM task_items WHERE task_list_id = ?1 ORDER BY position ASC, created_at ASC")
        .map_err(|error| format!("Failed to prepare task item query: {error}"))?;
    let rows = stmt
        .query_map(params![task_list_id], row_to_task_item)
        .map_err(|error| format!("Failed to query task items: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read task items: {error}"))
}

fn get_task_list_db(path: &PathBuf, conversation_id: &str) -> Result<Option<TaskList>, String> {
    let conn = open_database(path)?;
    let base = conn
        .query_row(
            "SELECT * FROM task_lists WHERE conversation_id = ?1",
            params![conversation_id],
            row_to_task_list_base,
        )
        .optional()
        .map_err(|error| format!("Failed to query task list: {error}"))?;
    let Some((id, conversation_id, title, status, last_run_id, created_at, updated_at)) = base else {
        return Ok(None);
    };
    let items = load_task_items_db(path, &id)?;
    if items.is_empty() {
        return Ok(None);
    }
    Ok(Some(TaskList {
        id,
        conversation_id,
        title,
        status,
        last_run_id,
        created_at,
        updated_at,
        items,
    }))
}

fn next_message_sequence_db(path: &PathBuf, conversation_id: &str) -> Result<i64, String> {
    let conn = open_database(path)?;
    let max_sequence: Option<i64> = conn
        .query_row(
            "SELECT MAX(sequence) FROM messages WHERE conversation_id = ?1",
            params![conversation_id],
            |row| row.get(0),
        )
        .map_err(|error| format!("Failed to query message sequence: {error}"))?;
    Ok(max_sequence.unwrap_or(0) + 1)
}

fn has_active_run_db(path: &PathBuf, conversation_id: &str) -> Result<bool, String> {
    let conn = open_database(path)?;
    let count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM runs WHERE conversation_id = ?1 AND status IN ('running', 'waitingApproval')",
            params![conversation_id],
            |row| row.get(0),
        )
        .map_err(|error| format!("Failed to query active run: {error}"))?;
    Ok(count > 0)
}

fn get_run_db(path: &PathBuf, run_id: &str) -> Result<Option<ChatRun>, String> {
    let conn = open_database(path)?;
    conn.query_row(
        "SELECT * FROM runs WHERE id = ?1",
        params![run_id],
        row_to_run,
    )
    .optional()
    .map_err(|error| format!("Failed to query run: {error}"))
}

fn mark_interrupted_runs_db(path: &PathBuf) -> Result<(), String> {
    let conn = open_database(path)?;
    let timestamp = now();
    conn.execute(
        "UPDATE runs SET status = 'cancelled', cancelled_at = ?1, updated_at = ?1, error = COALESCE(error, 'Generation interrupted.') WHERE status IN ('running', 'waitingApproval')",
        params![timestamp],
    )
    .map_err(|error| format!("Failed to mark interrupted runs: {error}"))?;
    conn.execute(
        "UPDATE messages SET status = 'cancelled', content = CASE WHEN TRIM(content) = '' THEN 'Generation interrupted.' ELSE content END, error = COALESCE(error, 'Generation was interrupted before completion.'), updated_at = ?1 WHERE status = 'streaming'",
        params![timestamp],
    )
    .map_err(|error| format!("Failed to mark interrupted messages: {error}"))?;
    conn.execute(
        "UPDATE tool_calls SET status = 'cancelled', approval_status = CASE WHEN approval_status = 'pending' THEN 'cancelled' ELSE approval_status END, updated_at = ?1 WHERE status IN ('running', 'waitingApproval')",
        params![timestamp],
    )
    .map_err(|error| format!("Failed to mark interrupted tool calls: {error}"))?;
    Ok(())
}

fn load_providers_from_disk(app: &AppHandle) -> Result<Vec<ProviderConfig>, String> {
    let path = provider_store_path(app)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let contents =
        fs::read_to_string(path).map_err(|error| format!("Failed to read providers: {error}"))?;
    serde_json::from_str(&contents).map_err(|error| format!("Failed to parse providers: {error}"))
}

fn save_providers_to_disk(app: &AppHandle, providers: &[ProviderConfig]) -> Result<(), String> {
    let path = provider_store_path(app)?;
    let contents = serde_json::to_string_pretty(providers)
        .map_err(|error| format!("Failed to encode providers: {error}"))?;
    fs::write(path, contents).map_err(|error| format!("Failed to save providers: {error}"))
}

fn load_mcp_servers_from_disk(app: &AppHandle) -> Result<Vec<McpServerConfig>, String> {
    let path = mcp_store_path(app)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let contents =
        fs::read_to_string(path).map_err(|error| format!("Failed to read MCP servers: {error}"))?;
    serde_json::from_str(&contents).map_err(|error| format!("Failed to parse MCP servers: {error}"))
}

fn save_mcp_servers_to_disk(app: &AppHandle, servers: &[McpServerConfig]) -> Result<(), String> {
    let path = mcp_store_path(app)?;
    let contents = serde_json::to_string_pretty(servers)
        .map_err(|error| format!("Failed to encode MCP servers: {error}"))?;
    fs::write(path, contents).map_err(|error| format!("Failed to save MCP servers: {error}"))
}

fn seed_state() -> AppState {
    let providers = Vec::new();

    let created_at = now();
    let starter = Conversation {
        id: "conv_starter".into(),
        title: "Daily Workbench".into(),
        created_at: created_at.clone(),
        updated_at: created_at,
        system_prompt: Some("You are a concise senior engineering partner.".into()),
        provider_id: "local".into(),
        model_id: "local/mock".into(),
        temperature: 0.7,
        top_p: Some(0.9),
        max_tokens: Some(2048),
        mcp_profile_id: Some("mcp_profile_default".into()),
        quick_panel_mcp_enabled: None,
    };

    Arc::new(Mutex::new(AppStateInner {
        providers,
        conversations: vec![starter],
        messages: HashMap::from([("conv_starter".into(), Vec::new())]),
        task_lists_by_conversation_id: HashMap::new(),
        mcp_servers: vec![McpServerConfig {
            id: "mcp_fs".into(),
            name: "Filesystem Tools".into(),
            transport: "stdio".into(),
            command: "npx".into(),
            args: vec![
                "-y".into(),
                "@modelcontextprotocol/server-filesystem".into(),
                "/Users/fwgood/WebstormProjects/tinya".into(),
            ],
            env: Vec::new(),
            url: None,
            headers: HashMap::new(),
            enabled: true,
            status: "stopped".into(),
            last_error: None,
            tools: Vec::new(),
            resources: Vec::new(),
            prompts: Vec::new(),
        }],
        mcp_profiles: vec![McpProfile {
            id: "mcp_profile_default".into(),
            name: "Default local tools".into(),
            server_ids: vec!["mcp_fs".into()],
        }],
        runs: HashMap::new(),
        tool_calls: HashMap::new(),
        mcp_clients: HashMap::new(),
        mcp_tool_approvals: HashMap::new(),
        active_runs: HashMap::new(),
        db_path: PathBuf::new(),
        log_path: PathBuf::new(),
    }))
}

fn parse_env(entries: &[String]) -> HashMap<String, String> {
    entries
        .iter()
        .filter_map(|entry| {
            let (key, value) = entry.split_once('=')?;
            Some((key.trim().to_string(), value.trim().to_string()))
        })
        .filter(|(key, _)| !key.is_empty())
        .collect()
}

fn to_json_object(value: Value) -> JsonObject {
    match value {
        Value::Object(map) => map,
        _ => JsonObject::new(),
    }
}

fn sanitize_tool_name(input: &str) -> String {
    let mut output = String::new();
    for character in input.chars() {
        if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
            output.push(character);
        } else {
            output.push('_');
        }
    }
    if output.is_empty() {
        "tool".into()
    } else {
        output.chars().take(64).collect()
    }
}

fn exposed_tool_name(server_id: &str, tool_name: &str) -> String {
    format!(
        "mcp__{}__{}",
        sanitize_tool_name(server_id),
        sanitize_tool_name(tool_name)
    )
}

fn tool_use_system_prompt(user_system_prompt: Option<String>) -> String {
    let tool_instruction = "When you need to use tools, first write a short sentence describing what you are about to do and why. Then request the tool call. After the tool result is returned, continue with the final answer. Do not silently call tools while showing no assistant text.\n\nWhen the user asks for a plan, TODO list, task breakdown, execution checklist, implementation steps, or asks to update progress on such work, call the update_task_list tool to create or replace the conversation task list. Reuse the same conversation task list on follow-up turns. Always provide a short, specific title for the task list. Do not call update_task_list for ordinary casual chat.";
    match user_system_prompt.filter(|prompt| !prompt.trim().is_empty()) {
        Some(prompt) => format!("{prompt}\n\n{tool_instruction}"),
        None => tool_instruction.into(),
    }
}

fn emit_run_event(app: &AppHandle, event: AppRunEvent) {
    let _ = app.emit("app://run-event", event);
}

fn emit_conversation_upserted(app: &AppHandle, conversation: &Conversation) {
    let _ = app.emit("app://conversation-upserted", conversation);
}

fn emit_conversation_deleted(app: &AppHandle, conversation_id: &str) {
    let _ = app.emit(
        "app://conversation-deleted",
        json!({ "conversationId": conversation_id }),
    );
}

fn normalize_task_item_status(status: &str) -> &'static str {
    match status.trim().to_lowercase().as_str() {
        "doing" | "in_progress" | "in-progress" | "in progress" => "doing",
        "done" | "completed" | "complete" => "done",
        "cancelled" | "canceled" | "skipped" => "cancelled",
        _ => "todo",
    }
}

fn summarize_tool_result(result: &Value) -> String {
    let mut text_parts = Vec::new();
    if let Some(content) = result.get("content").and_then(Value::as_array) {
        for item in content {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                text_parts.push(text.to_string());
            }
        }
    }
    if text_parts.is_empty() {
        serde_json::to_string(result)
            .unwrap_or_else(|_| "Tool returned an unreadable result.".into())
    } else {
        text_parts.join("\n")
    }
    .chars()
    .take(24_000)
    .collect()
}

fn tool_needs_approval(tool: &McpToolSummary) -> Option<String> {
    let lower_name = tool.name.to_lowercase();
    let suspicious = [
        "write", "delete", "remove", "create", "update", "edit", "patch", "move", "rename", "exec",
        "run", "shell", "http", "post", "send", "network",
    ]
    .iter()
    .any(|needle| lower_name.contains(needle));

    if tool.read_only_hint == Some(true)
        && tool.destructive_hint != Some(true)
        && tool.open_world_hint != Some(true)
        && !suspicious
    {
        return None;
    }

    if tool.destructive_hint == Some(true) {
        Some("Tool is marked as potentially destructive.".into())
    } else if tool.open_world_hint == Some(true) {
        Some("Tool may interact with external systems.".into())
    } else if suspicious {
        Some("Tool name suggests write, execution, network, or mutation side effects.".into())
    } else {
        Some("Tool is not explicitly marked read-only.".into())
    }
}

fn normalize_mcp_server(mut server: McpServerConfig) -> McpServerConfig {
    if server.transport.is_empty() {
        server.transport = "stdio".into();
    }
    if server.status.is_empty() || server.status == "running" || server.status == "starting" {
        server.status = "stopped".into();
    }
    server
}

fn is_mcp_method_not_found(error: &str) -> bool {
    error.contains("-32601") || error.to_lowercase().contains("method not found")
}

async fn discover_mcp_capabilities(
    client: &Arc<Mutex<McpClient>>,
) -> Result<
    (
        Vec<McpToolSummary>,
        Vec<McpResourceSummary>,
        Vec<McpPromptSummary>,
    ),
    String,
> {
    let client = client.lock().await;
    let tools = match client.list_all_tools().await {
        Ok(tools) => tools
            .into_iter()
            .map(|tool| McpToolSummary {
                name: tool.name.to_string(),
                title: tool.title.map(|value| value.to_string()),
                description: tool.description.map(|value| value.to_string()),
                input_schema: Value::Object((*tool.input_schema).clone()),
                read_only_hint: tool
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.read_only_hint),
                destructive_hint: tool
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.destructive_hint),
                open_world_hint: tool
                    .annotations
                    .as_ref()
                    .and_then(|annotations| annotations.open_world_hint),
            })
            .collect(),
        Err(error) if is_mcp_method_not_found(&error.to_string()) => Vec::new(),
        Err(error) => return Err(format!("Failed to list MCP tools: {error}")),
    };

    let resources = match client.list_all_resources().await {
        Ok(resources) => resources
            .into_iter()
            .map(|resource| McpResourceSummary {
                uri: resource.uri.clone(),
                name: resource.name.clone(),
                title: resource.title.clone(),
                description: resource.description.clone(),
                mime_type: resource.mime_type.clone(),
            })
            .collect(),
        Err(error) if is_mcp_method_not_found(&error.to_string()) => Vec::new(),
        Err(error) => return Err(format!("Failed to list MCP resources: {error}")),
    };

    let prompts = match client.list_all_prompts().await {
        Ok(prompts) => prompts
            .into_iter()
            .map(|prompt| McpPromptSummary {
                name: prompt.name,
                title: prompt.title,
                description: prompt.description,
                arguments: prompt
                    .arguments
                    .unwrap_or_default()
                    .into_iter()
                    .map(|argument| McpPromptArgumentSummary {
                        name: argument.name,
                        description: argument.description,
                        required: argument.required,
                    })
                    .collect(),
            })
            .collect(),
        Err(error) if is_mcp_method_not_found(&error.to_string()) => Vec::new(),
        Err(error) => return Err(format!("Failed to list MCP prompts: {error}")),
    };

    Ok((tools, resources, prompts))
}

fn mcp_status_event(server: &McpServerConfig) -> Value {
    json!({
        "serverId": server.id,
        "status": server.status,
        "lastError": server.last_error,
    })
}

async fn mcp_server_start_inner(
    app: AppHandle,
    state: AppState,
    server_id: String,
) -> Result<McpServerConfig, String> {
    let server = {
        let mut state = state.lock().await;
        let server = state
            .mcp_servers
            .iter_mut()
            .find(|item| item.id == server_id)
            .ok_or_else(|| "MCP server not found".to_string())?;
        server.status = "starting".into();
        server.last_error = None;
        let _ = app.emit("mcp://status-changed", mcp_status_event(server));
        server.clone()
    };

    let client = match server.transport.as_str() {
        "stdio" => {
            if server.command.trim().is_empty() {
                return Err("MCP stdio server requires a command.".into());
            }
            let env = parse_env(&server.env);
            let command = tokio::process::Command::new(&server.command).configure(|cmd| {
                cmd.args(&server.args);
                for (key, value) in &env {
                    cmd.env(key, value);
                }
            });
            let transport = TokioChildProcess::new(command)
                .map_err(|error| format!("Failed to start MCP stdio process: {error}"))?;
            ().serve(transport)
                .await
                .map_err(|error| format!("Failed to initialize MCP stdio server: {error}"))?
        }
        "streamableHttp" => {
            let url = server
                .url
                .as_ref()
                .filter(|url| !url.trim().is_empty())
                .ok_or_else(|| "MCP Streamable HTTP server requires a URL.".to_string())?;
            let mut custom_headers = HashMap::new();
            for (key, value) in &server.headers {
                let header_name = HeaderName::from_bytes(key.as_bytes())
                    .map_err(|error| format!("Invalid MCP HTTP header name '{key}': {error}"))?;
                let header_value = HeaderValue::from_str(value).map_err(|error| {
                    format!("Invalid MCP HTTP header value for '{key}': {error}")
                })?;
                custom_headers.insert(header_name, header_value);
            }
            let config = StreamableHttpClientTransportConfig::with_uri(url.clone())
                .custom_headers(custom_headers);
            let transport = StreamableHttpClientTransport::from_config(config);
            ().serve(transport)
                .await
                .map_err(|error| format!("Failed to initialize MCP HTTP server: {error}"))?
        }
        other => return Err(format!("Unsupported MCP transport: {other}")),
    };

    let client = Arc::new(Mutex::new(client));
    let (tools, resources, prompts) = discover_mcp_capabilities(&client).await?;

    let saved = {
        let mut state = state.lock().await;
        state
            .mcp_clients
            .insert(server_id.clone(), McpClientEntry { client });
        let server = state
            .mcp_servers
            .iter_mut()
            .find(|item| item.id == server_id)
            .ok_or_else(|| "MCP server not found after startup".to_string())?;
        server.status = "running".into();
        server.last_error = None;
        server.tools = tools;
        server.resources = resources;
        server.prompts = prompts;
        server.clone()
    };
    let _ = app.emit("mcp://status-changed", mcp_status_event(&saved));
    let _ = app.emit("mcp://capabilities-changed", saved.clone());
    Ok(saved)
}

async fn mcp_server_stop_inner(
    app: AppHandle,
    state: AppState,
    server_id: String,
) -> Result<McpServerConfig, String> {
    let entry = {
        let mut state = state.lock().await;
        state.mcp_clients.remove(&server_id)
    };
    if let Some(entry) = entry {
        let mut client = entry.client.lock().await;
        let _ = client.close_with_timeout(Duration::from_secs(2)).await;
    }
    let saved = {
        let mut state = state.lock().await;
        let server = state
            .mcp_servers
            .iter_mut()
            .find(|item| item.id == server_id)
            .ok_or_else(|| "MCP server not found".to_string())?;
        server.status = "stopped".into();
        server.clone()
    };
    let _ = app.emit("mcp://status-changed", mcp_status_event(&saved));
    Ok(saved)
}

#[tauri::command]
async fn provider_list_configs(state: State<'_, AppState>) -> Result<Vec<ProviderConfig>, String> {
    let mut providers = state.lock().await.providers.clone();
    providers.reverse();
    Ok(providers)
}

#[tauri::command]
async fn provider_save_config(
    payload: ProviderConfigPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ProviderConfig, String> {
    let mut state = state.lock().await;
    let model_ids = if payload.model_ids.is_empty() {
        vec![payload.default_model.clone()]
    } else {
        payload.model_ids
    };
    let model_states = model_ids
        .iter()
        .map(|model_id| {
            (
                model_id.clone(),
                payload.model_states.get(model_id).copied().unwrap_or(true),
            )
        })
        .collect();
    let provider = ProviderConfig {
        id: payload.id,
        provider_type: payload.provider_type,
        label: payload.label,
        base_url: payload.base_url,
        default_model: payload.default_model.clone(),
        model_ids,
        model_states,
        enabled: payload.enabled,
        secret_ref: payload.secret_ref,
        api_key: payload.api_key.filter(|key| !key.trim().is_empty()),
    };
    if let Some(existing) = state
        .providers
        .iter_mut()
        .find(|item| item.id == provider.id)
    {
        *existing = provider.clone();
    } else {
        state.providers.push(provider.clone());
    }
    save_providers_to_disk(&app, &state.providers)?;
    Ok(provider)
}

#[tauri::command]
async fn provider_validate_config(
    provider_id: String,
    state: State<'_, AppState>,
) -> Result<String, String> {
    let state = state.lock().await;
    state
        .providers
        .iter()
        .find(|item| item.id == provider_id && item.enabled)
        .map(|provider| format!("{} config is structurally valid", provider.label))
        .ok_or_else(|| "Provider not found or disabled".into())
}

#[tauri::command]
async fn conversation_list(state: State<'_, AppState>) -> Result<Vec<Conversation>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.exists() {
        let conversations = load_conversations_db(&db_path)?;
        let mut state = state.lock().await;
        state.conversations = conversations.clone();
        return Ok(conversations);
    }
    let mut conversations = state.lock().await.conversations.clone();
    conversations.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(conversations)
}

#[tauri::command]
async fn conversation_create(
    payload: ConversationPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Conversation, String> {
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    let fallback_provider_id = state
        .providers
        .first()
        .map(|provider| provider.id.clone())
        .unwrap_or_else(|| "local".into());
    let fallback_model_id = state
        .providers
        .first()
        .map(|provider| provider.default_model.clone())
        .unwrap_or_else(|| "local/mock".into());
    let timestamp = now();
    let conversation = Conversation {
        id: payload.id.unwrap_or_else(|| id("conv")),
        title: payload
            .title
            .unwrap_or_else(|| NEW_CONVERSATION_TITLE.into()),
        created_at: timestamp.clone(),
        updated_at: timestamp,
        system_prompt: payload.system_prompt,
        provider_id: payload.provider_id.unwrap_or(fallback_provider_id),
        model_id: payload.model_id.unwrap_or(fallback_model_id),
        temperature: payload.temperature.unwrap_or(0.7),
        top_p: payload.top_p.or(Some(0.9)),
        max_tokens: payload.max_tokens.or(Some(2048)),
        mcp_profile_id: payload.mcp_profile_id,
        quick_panel_mcp_enabled: payload.quick_panel_mcp_enabled,
    };
    state.messages.entry(conversation.id.clone()).or_default();
    state.conversations.push(conversation.clone());
    if !db_path.as_os_str().is_empty() {
        insert_conversation_db(&db_path, &conversation)?;
    }
    refresh_tray_menu(&app, &state.conversations);
    emit_conversation_upserted(&app, &conversation);
    Ok(conversation)
}

#[tauri::command]
async fn conversation_update(
    payload: ConversationPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<Conversation, String> {
    let id = payload
        .id
        .ok_or_else(|| "Missing conversation id".to_string())?;
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    let conversation = state
        .conversations
        .iter_mut()
        .find(|item| item.id == id)
        .ok_or_else(|| "Conversation not found".to_string())?;

    if let Some(title) = payload.title {
        conversation.title = title;
    }
    if let Some(system_prompt) = payload.system_prompt {
        conversation.system_prompt = Some(system_prompt);
    }
    if let Some(provider_id) = payload.provider_id {
        conversation.provider_id = provider_id;
    }
    if let Some(model_id) = payload.model_id {
        conversation.model_id = model_id;
    }
    if let Some(temperature) = payload.temperature {
        conversation.temperature = temperature;
    }
    if let Some(top_p) = payload.top_p {
        conversation.top_p = Some(top_p);
    }
    if let Some(max_tokens) = payload.max_tokens {
        conversation.max_tokens = Some(max_tokens);
    }
    if let Some(quick_panel_mcp_enabled) = payload.quick_panel_mcp_enabled {
        conversation.quick_panel_mcp_enabled = Some(quick_panel_mcp_enabled);
    }
    conversation.mcp_profile_id = payload
        .mcp_profile_id
        .or_else(|| conversation.mcp_profile_id.clone());
    conversation.updated_at = now();
    let conversation = conversation.clone();
    if !db_path.as_os_str().is_empty() {
        insert_conversation_db(&db_path, &conversation)?;
    }
    refresh_tray_menu(&app, &state.conversations);
    emit_conversation_upserted(&app, &conversation);
    Ok(conversation)
}

#[tauri::command]
async fn conversation_delete(
    conversation_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    state.messages.remove(&conversation_id);
    state.tool_calls.remove(&conversation_id);
    state.task_lists_by_conversation_id.remove(&conversation_id);
    state
        .conversations
        .retain(|item| item.id != conversation_id);
    if !db_path.as_os_str().is_empty() {
        let conn = open_database(&db_path)?;
        conn.execute(
            "DELETE FROM task_items WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete task items: {error}"))?;
        conn.execute(
            "DELETE FROM task_lists WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete task lists: {error}"))?;
        conn.execute(
            "DELETE FROM tool_calls WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete tool calls: {error}"))?;
        conn.execute(
            "DELETE FROM runs WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete runs: {error}"))?;
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete messages: {error}"))?;
        conn.execute(
            "DELETE FROM conversations WHERE id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete conversation: {error}"))?;
    }
    refresh_tray_menu(&app, &state.conversations);
    emit_conversation_deleted(&app, &conversation_id);
    Ok(())
}

#[tauri::command]
async fn message_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<Message>, String> {
    let db_path = state.lock().await.db_path.clone();
    if !db_path.as_os_str().is_empty() {
        let messages = load_messages_db(&db_path, &conversation_id)?;
        state
            .lock()
            .await
            .messages
            .insert(conversation_id.clone(), messages.clone());
        return Ok(messages);
    }
    Ok(state
        .lock()
        .await
        .messages
        .get(&conversation_id)
        .cloned()
        .unwrap_or_default())
}

#[tauri::command]
async fn conversation_runs(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<ChatRun>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        let state = state.lock().await;
        return Ok(state
            .runs
            .values()
            .filter(|run| run.conversation_id == conversation_id)
            .cloned()
            .collect());
    }
    let runs = load_runs_db(&db_path, &conversation_id)?;
    let mut state = state.lock().await;
    for run in &runs {
        state.runs.insert(run.id.clone(), run.clone());
    }
    Ok(runs)
}

#[tauri::command]
async fn tool_call_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<ToolCall>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(state
            .lock()
            .await
            .tool_calls
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default());
    }
    let tool_calls = load_tool_calls_db(&db_path, &conversation_id)?;
    state
        .lock()
        .await
        .tool_calls
        .insert(conversation_id.clone(), tool_calls.clone());
    Ok(tool_calls)
}

#[tauri::command]
async fn task_list_get(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Option<TaskList>, String> {
    {
        let state = state.lock().await;
        if let Some(task_list) = state.task_lists_by_conversation_id.get(&conversation_id) {
            return Ok(Some(task_list.clone()));
        }
        if state.db_path.as_os_str().is_empty() {
            return Ok(None);
        }
    }

    let db_path = {
        let state = state.lock().await;
        state.db_path.clone()
    };
    let task_list = get_task_list_db(&db_path, &conversation_id)?;
    if let Some(task_list) = &task_list {
        let mut state = state.lock().await;
        state
            .task_lists_by_conversation_id
            .insert(conversation_id.clone(), task_list.clone());
    }
    Ok(task_list)
}

#[tauri::command]
async fn chat_run_start(
    payload: ChatStartPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ChatRunStartResult, String> {
    let mut state_guard = state.lock().await;
    let db_path = state_guard.db_path.clone();
    if !db_path.as_os_str().is_empty() && has_active_run_db(&db_path, &payload.conversation_id)? {
        return Err("This conversation already has a running request.".into());
    }
    let conversation = state_guard
        .conversations
        .iter_mut()
        .find(|item| item.id == payload.conversation_id)
        .ok_or_else(|| "Conversation not found".to_string())?;
    let timestamp = now();
    conversation.updated_at = timestamp;

    let conversation_id_for_messages = conversation.id.clone();
    let temperature = conversation.temperature;
    let top_p = conversation.top_p;
    let max_tokens = conversation.max_tokens;
    let system_prompt = conversation.system_prompt.clone();
    let provider_id = conversation.provider_id.clone();
    let model_id_for_messages = conversation.model_id.clone();
    let conversation_snapshot = conversation.clone();
    let run_id = id("run");
    let sequence = if db_path.as_os_str().is_empty() {
        state_guard
            .messages
            .get(&conversation_id_for_messages)
            .map(|messages| messages.len() as i64 + 1)
            .unwrap_or(1)
    } else {
        next_message_sequence_db(&db_path, &conversation_id_for_messages)?
    };
    let user_message = Message {
        id: id("msg"),
        conversation_id: conversation_id_for_messages.clone(),
        run_id: Some(run_id.clone()),
        sequence,
        role: "user".into(),
        content: payload.content.clone(),
        status: "done".into(),
        provider_id: provider_id.clone(),
        model_id: model_id_for_messages.clone(),
        token_usage: None,
        error: None,
    };
    let assistant_message = Message {
        id: id("msg"),
        conversation_id: conversation_id_for_messages.clone(),
        run_id: Some(run_id.clone()),
        sequence: sequence + 1,
        role: "assistant".into(),
        content: String::new(),
        status: "streaming".into(),
        provider_id: provider_id.clone(),
        model_id: model_id_for_messages.clone(),
        token_usage: None,
        error: None,
    };
    let run = ChatRun {
        id: run_id.clone(),
        conversation_id: conversation_id_for_messages.clone(),
        status: "running".into(),
        current_assistant_message_id: Some(assistant_message.id.clone()),
        created_at: now(),
        updated_at: now(),
        cancelled_at: None,
        error: None,
    };

    state_guard
        .messages
        .entry(conversation_id_for_messages)
        .or_default()
        .extend([user_message.clone(), assistant_message.clone()]);
    state_guard.runs.insert(run.id.clone(), run.clone());

    if !db_path.as_os_str().is_empty() {
        insert_conversation_db(&db_path, &conversation_snapshot)?;
        insert_message_db(&db_path, &user_message)?;
        insert_message_db(&db_path, &assistant_message)?;
        insert_run_db(&db_path, &run)?;
    }

    let history = state_guard
        .messages
        .get(&assistant_message.conversation_id)
        .cloned()
        .unwrap_or_default();
    let provider = state_guard
        .providers
        .iter()
        .find(|item| item.id == provider_id)
        .or_else(|| {
            state_guard.providers.iter().find(|item| {
                let models = if item.model_ids.is_empty() {
                    vec![item.default_model.as_str()]
                } else {
                    item.model_ids.iter().map(String::as_str).collect()
                };
                models.contains(&model_id_for_messages.as_str())
                    && item
                        .model_states
                        .get(&model_id_for_messages)
                        .copied()
                        .unwrap_or(true)
            })
        })
        .filter(|item| item.enabled)
        .cloned();
    let api_key = provider
        .as_ref()
        .and_then(|provider| provider.api_key.clone());
    let state_for_task = state.inner().clone();
    let run_id_for_task = run_id.clone();
    let conversation_id = assistant_message.conversation_id.clone();
    let message_id = assistant_message.id.clone();
    let model_id = assistant_message.model_id.clone();
    write_app_debug_log(
        &app,
        "run.start",
        json!({
            "conversationId": &conversation_id,
            "conversationTitle": &conversation_snapshot.title,
            "runId": &run_id,
            "userMessageId": &user_message.id,
            "assistantMessageId": &message_id,
            "providerId": &provider_id,
            "modelId": &model_id,
            "quickPanelMcpEnabled": conversation_snapshot.quick_panel_mcp_enabled,
            "historyLen": history.len(),
            "temperature": temperature,
            "promptLen": payload.content.len(),
            "promptPreview": preview(&payload.content, 500),
        }),
    );
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "run.started".into(),
            conversation_id: conversation_id.clone(),
            run_id: run_id.clone(),
            message_id: Some(message_id.clone()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: Some(run.clone()),
            tool_call: None,
            task_list: None,
            approval: None,
        },
    );
    for message in [user_message.clone(), assistant_message.clone()] {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "message.created".into(),
                conversation_id: message.conversation_id.clone(),
                run_id: run_id.clone(),
                message_id: Some(message.id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(message),
                run: None,
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
    if conversation_snapshot.title == NEW_CONVERSATION_TITLE
        && sequence == 1
        && !payload.content.trim().is_empty()
    {
        if let (Some(provider), Some(api_key)) = (provider.clone(), api_key.clone()) {
            let app_for_title = app.clone();
            let state_for_title = state_for_task.clone();
            let conversation_id_for_title = conversation_id.clone();
            let run_id_for_title = run_id.clone();
            let model_id_for_title = model_id.clone();
            let query_for_title = payload.content.clone();
            tauri::async_runtime::spawn(async move {
                generate_conversation_title(
                    app_for_title,
                    state_for_title,
                    conversation_id_for_title,
                    run_id_for_title,
                    provider,
                    api_key,
                    model_id_for_title,
                    query_for_title,
                )
                .await;
            });
        }
    }
    let handle = tauri::async_runtime::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        let result = match (provider, api_key) {
            (Some(provider), Some(api_key)) => {
                stream_rig_openai_compatible(
                    app.clone(),
                    state_for_task.clone(),
                    run_id_for_task.clone(),
                    conversation_id.clone(),
                    message_id.clone(),
                    provider,
                    api_key,
                    model_id,
                    conversation_snapshot.title.clone(),
                    conversation_snapshot.quick_panel_mcp_enabled,
                    history,
                    system_prompt,
                    temperature,
                    top_p,
                    max_tokens,
                    payload.content.clone(),
                )
                .await
            }
            (Some(_), None) => Err(
                "Missing API key for selected provider. Please edit the provider and save its API key again.".into(),
            ),
            (None, _) => Err("No enabled provider/model is available for this conversation.".into()),
        };

        if let Err(error) = result {
            mark_stream_error(
                app,
                state_for_task,
                run_id_for_task,
                conversation_id,
                message_id,
                error,
            )
            .await;
        }
    });
    state_guard.active_runs.insert(run_id.clone(), handle);

    Ok(ChatRunStartResult {
        run,
        user_message,
        assistant_message,
    })
}

#[tauri::command]
async fn chat_run_cancel(
    run_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    if let Some(handle) = state.active_runs.remove(&run_id) {
        handle.abort();
    }
    let mut run = state
        .runs
        .get(&run_id)
        .cloned()
        .or_else(|| {
            if db_path.as_os_str().is_empty() {
                None
            } else {
                get_run_db(&db_path, &run_id).ok().flatten()
            }
        })
        .ok_or_else(|| "Run not found".to_string())?;
    run.status = "cancelled".into();
    run.cancelled_at = Some(now());
    run.updated_at = now();
    run.error = Some("Generation stopped by user.".into());
    let conversation_id = run.conversation_id.clone();
    let message_id = run.current_assistant_message_id.clone();
    state.runs.insert(run.id.clone(), run.clone());
    let mut updated_message = None;
    let mut updated_tool_calls = Vec::new();
    let mut resolved_approval_tool_call_ids = Vec::new();
    let mut approval_ids_to_remove = Vec::new();
    if let Some(message_id) = message_id.clone() {
        if let Some(messages) = state.messages.get_mut(&conversation_id) {
            if let Some(message) = messages.iter_mut().find(|item| item.id == message_id) {
                message.status = "cancelled".into();
                if message.content.trim().is_empty() {
                    message.content = "Generation stopped.".into();
                }
                message.error = Some("Generation stopped by user.".into());
                updated_message = Some(message.clone());
                if !db_path.as_os_str().is_empty() {
                    let _ = insert_message_db(&db_path, message);
                }
            }
        }
    }
    if let Some(calls) = state.tool_calls.get_mut(&conversation_id) {
        for call in calls.iter_mut().filter(|item| item.run_id == run_id) {
            if call.status == "running" || call.status == "waitingApproval" {
                call.status = "cancelled".into();
                call.updated_at = now();
                if call.approval_status.as_deref() == Some("pending") {
                    call.approval_status = Some("cancelled".into());
                    if let Some(approval_id) = &call.approval_id {
                        approval_ids_to_remove.push(approval_id.clone());
                    }
                    resolved_approval_tool_call_ids.push(call.id.clone());
                }
                updated_tool_calls.push(call.clone());
            }
        }
    }
    for approval_id in approval_ids_to_remove {
        if let Some(sender) = state.mcp_tool_approvals.remove(&approval_id) {
            let _ = sender.send(false);
        }
    }
    if !db_path.as_os_str().is_empty() {
        insert_run_db(&db_path, &run)?;
        let conn = open_database(&db_path)?;
        conn.execute(
            "UPDATE tool_calls SET status = 'cancelled', approval_status = CASE WHEN approval_status = 'pending' THEN 'cancelled' ELSE approval_status END, updated_at = ?1 WHERE run_id = ?2 AND status IN ('running', 'waitingApproval')",
            params![now(), run_id],
        )
        .map_err(|error| format!("Failed to cancel tool calls: {error}"))?;
    }
    let conversation_title = state
        .conversations
        .iter()
        .find(|item| item.id == conversation_id)
        .map(|item| item.title.clone())
        .unwrap_or_default();
    write_debug_log(
        &state.log_path,
        "run.cancel",
        json!({
            "conversationId": &conversation_id,
            "conversationTitle": conversation_title,
            "runId": &run.id,
            "messageId": &message_id,
            "updatedMessageContentLen": updated_message
                .as_ref()
                .map(|message| message.content.len())
                .unwrap_or(0),
            "cancelledToolCalls": updated_tool_calls.len(),
            "resolvedApprovals": resolved_approval_tool_call_ids.len(),
        }),
    );
    if let Some(message) = updated_message {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "message.updated".into(),
                conversation_id: conversation_id.clone(),
                run_id: run.id.clone(),
                message_id: Some(message.id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(message),
                run: None,
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
    for tool_call in updated_tool_calls {
        let event_type = if resolved_approval_tool_call_ids
            .iter()
            .any(|item| item == &tool_call.id)
        {
            "approval.resolved"
        } else {
            "tool.updated"
        };
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: event_type.into(),
                conversation_id: conversation_id.clone(),
                run_id: run.id.clone(),
                message_id: message_id.clone(),
                tool_call_id: Some(tool_call.id.clone()),
                delta: None,
                message: None,
                run: Some(run.clone()),
                tool_call: Some(tool_call),
                task_list: None,
                approval: None,
            },
        );
    }
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "run.finished".into(),
            conversation_id,
            run_id: run.id.clone(),
            message_id,
            tool_call_id: None,
            delta: None,
            message: None,
            run: Some(run),
            tool_call: None,
            task_list: None,
            approval: None,
        },
    );
    Ok(())
}

#[tauri::command]
async fn chat_stream_start(
    payload: ChatStartPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ChatStartResult, String> {
    let result = chat_run_start(payload, app, state).await?;
    Ok(ChatStartResult {
        stream_id: result.run.id.clone(),
        run: result.run,
        user_message: result.user_message,
        assistant_message: result.assistant_message,
    })
}

#[tauri::command]
async fn chat_stream_cancel(
    stream_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    chat_run_cancel(stream_id, app, state).await
}

fn provider_base_url(provider: &ProviderConfig) -> String {
    provider
        .base_url
        .clone()
        .unwrap_or_else(|| match provider.provider_type.as_str() {
            "openrouter" => "https://openrouter.ai/api/v1".into(),
            _ => "https://api.openai.com/v1".into(),
        })
        .trim_end_matches('/')
        .to_string()
}

fn is_openai_compatible_provider(provider: &ProviderConfig) -> bool {
    matches!(provider.provider_type.as_str(), "openai" | "openrouter")
        || provider
            .base_url
            .as_ref()
            .is_some_and(|url| !url.trim().is_empty())
}

fn provider_model_is_moonshot_kimi(provider: &ProviderConfig, model_id: &str) -> bool {
    let label = provider.label.to_ascii_lowercase();
    let provider_type = provider.provider_type.to_ascii_lowercase();
    let base_url = provider
        .base_url
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let model_id = model_id.to_ascii_lowercase();

    label.contains("kimi")
        || label.contains("moonshot")
        || provider_type.contains("kimi")
        || provider_type.contains("moonshot")
        || base_url.contains("api.kimi.com")
        || base_url.contains("api.moonshot")
        || model_id.contains("kimi")
        || model_id.contains("moonshot")
}

fn provider_model_is_deepseek_deepthink(provider: &ProviderConfig, model_id: &str) -> bool {
    let label = provider.label.to_ascii_lowercase();
    let provider_type = provider.provider_type.to_ascii_lowercase();
    let base_url = provider
        .base_url
        .as_deref()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let model_id = model_id.to_ascii_lowercase();

    label.contains("deepseek")
        || label.contains("deepthink")
        || provider_type.contains("deepseek")
        || provider_type.contains("deepthink")
        || base_url.contains("api.deepseek.com")
        || model_id.contains("deepseek")
        || model_id.contains("deepthink")
}

fn provider_model_requires_temperature_one(provider: &ProviderConfig, model_id: &str) -> bool {
    provider_model_is_moonshot_kimi(provider, model_id)
}

fn normalize_temperature_for_provider_model(
    provider: &ProviderConfig,
    model_id: &str,
    temperature: f32,
    disable_thinking: bool,
) -> f32 {
    if disable_thinking && provider_model_requires_temperature_one(provider, model_id) {
        0.6
    } else if provider_model_requires_temperature_one(provider, model_id) {
        1.0
    } else {
        temperature
    }
}

fn should_disable_thinking_for_provider_model(provider: &ProviderConfig, model_id: &str) -> bool {
    provider_model_is_moonshot_kimi(provider, model_id)
        || provider_model_is_deepseek_deepthink(provider, model_id)
}

fn clean_generated_title(value: &str) -> Option<String> {
    let title = value
        .lines()
        .next()
        .unwrap_or_default()
        .trim()
        .trim_matches(|ch| matches!(ch, '"' | '\'' | '`' | '“' | '”' | '‘' | '’'))
        .trim()
        .trim_end_matches(['.', '。', ':', '：'])
        .trim()
        .chars()
        .take(32)
        .collect::<String>();
    if title.is_empty() {
        None
    } else {
        Some(title)
    }
}

async fn generate_conversation_title(
    app: AppHandle,
    state: AppState,
    conversation_id: String,
    run_id: String,
    provider: ProviderConfig,
    api_key: String,
    model_id: String,
    user_query: String,
) {
    if !is_openai_compatible_provider(&provider) {
        return;
    }
    let client = match openai::CompletionsClient::builder()
        .api_key(&api_key)
        .base_url(&provider_base_url(&provider))
        .build()
    {
        Ok(client) => client,
        Err(error) => {
            write_app_debug_log(
                &app,
                "conversation.title.error",
                json!({
                    "conversationId": &conversation_id,
                    "runId": &run_id,
                    "error": format!("Failed to initialize title client: {error}"),
                }),
            );
            return;
        }
    };

    let disable_thinking = should_disable_thinking_for_provider_model(&provider, &model_id);
    let effective_temperature =
        normalize_temperature_for_provider_model(&provider, &model_id, 0.2, disable_thinking);
    let mut builder = client
        .agent(model_id.clone())
        .preamble("为用户的第一条消息生成一个简短、自然的会话标题。只输出标题本身，不要引号，不要解释，不要标点结尾。标题最多 16 个中文字符或 8 个英文单词。")
        .temperature(effective_temperature as f64)
        .max_tokens(32);
    if disable_thinking {
        builder = builder.additional_params(json!({
            "thinking": {
                "type": "disabled",
            },
        }));
    }
    let agent = builder.build();
    let prompt = format!("用户消息：\n{}", user_query.trim());
    let generated = match agent.prompt(prompt).await {
        Ok(value) => value,
        Err(error) => {
            write_app_debug_log(
                &app,
                "conversation.title.error",
                json!({
                    "conversationId": &conversation_id,
                    "runId": &run_id,
                    "providerId": &provider.id,
                    "modelId": &model_id,
                    "error": error.to_string(),
                }),
            );
            return;
        }
    };
    let Some(title) = clean_generated_title(&generated) else {
        return;
    };

    let updated = {
        let mut state = state.lock().await;
        let Some(conversation) = state
            .conversations
            .iter_mut()
            .find(|item| item.id == conversation_id)
        else {
            return;
        };
        if conversation.title != NEW_CONVERSATION_TITLE {
            return;
        }
        conversation.title = title;
        conversation.updated_at = now();
        let conversation = conversation.clone();
        if !state.db_path.as_os_str().is_empty() {
            if let Err(error) = insert_conversation_db(&state.db_path, &conversation) {
                write_debug_log(
                    &state.log_path,
                    "conversation.title.error",
                    json!({
                        "conversationId": &conversation_id,
                        "runId": &run_id,
                        "error": error,
                    }),
                );
                return;
            }
        }
        refresh_tray_menu(&app, &state.conversations);
        conversation
    };

    write_app_debug_log(
        &app,
        "conversation.title.updated",
        json!({
            "conversationId": &conversation_id,
            "runId": &run_id,
            "title": &updated.title,
        }),
    );
    emit_conversation_upserted(&app, &updated);
}

fn recent_conversations(conversations: &[Conversation]) -> Vec<Conversation> {
    let mut items = conversations.to_vec();
    items.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    items.into_iter().take(5).collect()
}

fn build_tray_menu(app: &AppHandle, conversations: &[Conversation]) -> Result<Menu<tauri::Wry>, String> {
    let show_main = MenuItem::with_id(app, MENU_SHOW_MAIN, "显示主窗口", true, None::<&str>)
        .map_err(|error| format!("Failed to create tray menu item: {error}"))?;
    let quit = MenuItem::with_id(app, MENU_QUIT, "退出", true, None::<&str>)
        .map_err(|error| format!("Failed to create tray menu item: {error}"))?;

    let recent = recent_conversations(conversations);
    let recent_submenu = if recent.is_empty() {
        let empty = MenuItem::with_id(
            app,
            format!("{MENU_RECENT_PREFIX}empty"),
            "暂无会话",
            false,
            None::<&str>,
        )
        .map_err(|error| format!("Failed to create tray menu item: {error}"))?;
        Submenu::with_items(app, "最近会话", true, &[&empty])
            .map_err(|error| format!("Failed to create tray submenu: {error}"))?
    } else {
        let mut items = Vec::with_capacity(recent.len());
        for conversation in &recent {
            let label = if conversation.title.chars().count() > 28 {
                format!("{}…", conversation.title.chars().take(28).collect::<String>())
            } else {
                conversation.title.clone()
            };
            let item = MenuItem::with_id(
                app,
                format!("{MENU_RECENT_PREFIX}{}", conversation.id),
                label,
                true,
                None::<&str>,
            )
            .map_err(|error| format!("Failed to create tray menu item: {error}"))?;
            items.push(item);
        }
        let refs = items.iter().map(|item| item as &dyn tauri::menu::IsMenuItem<_>).collect::<Vec<_>>();
        Submenu::with_items(app, "最近会话", true, &refs)
            .map_err(|error| format!("Failed to create tray submenu: {error}"))?
    };

    Menu::with_items(
        app,
        &[
            &show_main,
            &recent_submenu,
            &PredefinedMenuItem::separator(app)
                .map_err(|error| format!("Failed to create tray separator: {error}"))?,
            &quit,
        ],
    )
    .map_err(|error| format!("Failed to build tray menu: {error}"))
}

fn refresh_tray_menu(app: &AppHandle, conversations: &[Conversation]) {
    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        if let Ok(menu) = build_tray_menu(app, conversations) {
            let _ = tray.set_menu(Some(menu));
        }
    }
}

fn show_main_window(app: &AppHandle, conversation_id: Option<&str>) {
    let _ = app.emit("app://show-main-window", json!({ "visible": true }));
    if let Some(window) = app.get_webview_window("main") {
        let is_visible = window.is_visible().unwrap_or(false);
        let is_focused = window.is_focused().unwrap_or(false);
        let is_minimized = window.is_minimized().unwrap_or(false);
        let _ = window.set_focusable(true);
        if is_minimized {
            let _ = window.unminimize();
        }
        if !is_visible {
            let _ = window.show();
        }
        if !is_focused || !is_visible || is_minimized {
            let _ = window.set_focus();
        }
    }
    if let Some(conversation_id) = conversation_id {
        let _ = app.emit(
            "app://activate-conversation",
            json!({ "conversationId": conversation_id }),
        );
    }
}

fn show_quick_panel_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("quick-panel") {
        let _ = window.show();
        let _ = window.set_focus();
        let _ = window.center();
        let _ = app.emit("app://focus-quick-panel", json!({ "focus": true }));
    }
}

fn hide_quick_panel_window(app: &AppHandle) {
    let main_window = app.get_webview_window("main");
    let should_temporarily_disable_main_focus = main_window
        .as_ref()
        .is_some_and(|window| {
            window.is_visible().unwrap_or(false) && !window.is_focused().unwrap_or(false)
        });
    if should_temporarily_disable_main_focus {
        if let Some(window) = &main_window {
            let _ = window.set_focusable(false);
        }
    }
    if let Some(window) = app.get_webview_window("quick-panel") {
        let _ = window.hide();
    }
    if should_temporarily_disable_main_focus {
        if let Some(window) = main_window {
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(Duration::from_millis(120)).await;
                let _ = window.set_focusable(true);
            });
        }
    }
}

async fn collect_enabled_mcp_tools(
    state: &AppState,
    quick_panel_mcp_enabled: Option<bool>,
) -> Vec<McpRuntimeTool> {
    if matches!(quick_panel_mcp_enabled, Some(false)) {
        return Vec::new();
    }
    let state = state.lock().await;
    state
        .mcp_servers
        .iter()
        .filter(|server| server.enabled && server.status == "running")
        .flat_map(|server| {
            server.tools.iter().cloned().map(|tool| McpRuntimeTool {
                server_id: server.id.clone(),
                server_name: server.name.clone(),
                tool_name: tool.name.clone(),
                summary: tool,
            })
        })
        .collect()
}

fn run_context_from_snapshot(snapshot: &RunContextSnapshot, message_id: String) -> RunContext {
    RunContext {
        run_id: snapshot.run_id.clone(),
        conversation_id: snapshot.conversation_id.clone(),
        assistant_message_id: message_id,
        provider_id: snapshot.provider_id.clone(),
        model_id: snapshot.model_id.clone(),
    }
}

impl ToolDyn for McpRigTool {
    fn name(&self) -> String {
        self.exposed_name.clone()
    }

    fn definition<'a>(&'a self, _prompt: String) -> BoxFuture<'a, ToolDefinition> {
        async move {
            ToolDefinition {
                name: self.exposed_name.clone(),
                description: self
                    .tool
                    .summary
                    .description
                    .clone()
                    .or_else(|| self.tool.summary.title.clone())
                    .unwrap_or_else(|| format!("Call MCP tool {}", self.tool.tool_name)),
                parameters: self.tool.summary.input_schema.clone(),
            }
        }
        .boxed()
    }

    fn call<'a>(&'a self, args: String) -> BoxFuture<'a, Result<String, ToolError>> {
        async move {
            let arguments = serde_json::from_str::<Value>(&args).unwrap_or_else(|_| json!({}));
            let (client, log_path) = {
                let state = self.state.lock().await;
                (
                    state
                        .mcp_clients
                        .get(&self.tool.server_id)
                        .map(|entry| entry.client.clone()),
                    state.log_path.clone(),
                )
            };
            write_debug_log(
                &log_path,
                "mcp.call.start",
                json!({
                    "conversationId": &self.ctx.conversation_id,
                    "conversationTitle": &self.ctx.conversation_title,
                    "runId": &self.ctx.run_id,
                    "serverId": &self.tool.server_id,
                    "serverName": &self.tool.server_name,
                    "toolName": &self.tool.tool_name,
                    "exposedName": &self.exposed_name,
                    "argumentsLen": args.len(),
                    "argumentsPreview": preview(&args, 800),
                }),
            );
            let Some(client) = client else {
                write_debug_log(
                    &log_path,
                    "mcp.call.missing_server",
                    json!({
                        "conversationId": &self.ctx.conversation_id,
                        "conversationTitle": &self.ctx.conversation_title,
                        "runId": &self.ctx.run_id,
                        "serverId": &self.tool.server_id,
                        "serverName": &self.tool.server_name,
                        "toolName": &self.tool.tool_name,
                    }),
                );
                return Ok(format!(
                    "MCP server '{}' is not running.",
                    self.tool.server_name
                ));
            };

            let params = CallToolRequestParams::new(Cow::Owned(self.tool.tool_name.clone()))
                .with_arguments(to_json_object(arguments));
            let result = {
                let client = client.lock().await;
                client.call_tool(params).await
            };
            let summary = match result {
                Ok(result) => {
                    let value = serde_json::to_value(result)
                        .unwrap_or_else(|_| json!({"error": "Tool result could not be encoded"}));
                    summarize_tool_result(&value)
                }
                Err(error) => format!("MCP tool '{}' failed: {error}", self.tool.tool_name),
            };
            write_debug_log(
                &log_path,
                "mcp.call.end",
                json!({
                    "conversationId": &self.ctx.conversation_id,
                    "conversationTitle": &self.ctx.conversation_title,
                    "runId": &self.ctx.run_id,
                    "serverId": &self.tool.server_id,
                    "serverName": &self.tool.server_name,
                    "toolName": &self.tool.tool_name,
                    "resultLen": summary.len(),
                    "resultPreview": preview(&summary, 1200),
                }),
            );
            Ok(summary)
        }
        .boxed()
    }
}

impl ToolDyn for TaskListRigTool {
    fn name(&self) -> String {
        "update_task_list".into()
    }

    fn definition<'a>(&'a self, _prompt: String) -> BoxFuture<'a, ToolDefinition> {
        async move {
            ToolDefinition {
                name: "update_task_list".into(),
                description: "Create or replace the current conversation task list. Use this for plans, TODO lists, progress updates, and implementation checklists.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Short title for the task list." },
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string" },
                                    "content": { "type": "string" },
                                    "status": {
                                        "type": "string",
                                        "enum": ["todo", "doing", "done", "cancelled"]
                                    },
                                    "position": { "type": "integer" }
                                },
                                "required": ["content", "status", "position"],
                                "additionalProperties": false
                            }
                        }
                    },
                    "required": ["title", "items"],
                    "additionalProperties": false
                }),
            }
        }
        .boxed()
    }

    fn call<'a>(&'a self, args: String) -> BoxFuture<'a, Result<String, ToolError>> {
        async move {
            let input: TaskListToolInput = serde_json::from_str(&args)
                .map_err(|error| {
                    ToolError::ToolCallError(Box::new(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("Invalid task list payload: {error}"),
                    )))
                })?;
            let task_list = upsert_task_list_snapshot(
                &self.app,
                &self.state,
                &self.ctx,
                input,
            )
            .await
            .map_err(|error| {
                ToolError::ToolCallError(Box::new(std::io::Error::other(error)))
            })?;
            Ok(match task_list {
                Some(task_list) => format!(
                    "Updated task list with {} item(s).",
                    task_list.items.len()
                ),
                None => "Skipped task list update because no task items were provided.".into(),
            })
        }
        .boxed()
    }
}

async fn upsert_task_list_snapshot(
    app: &AppHandle,
    state: &AppState,
    snapshot: &RunContextSnapshot,
    input: TaskListToolInput,
) -> Result<Option<TaskList>, String> {
    let timestamp = now();
    let task_list = {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let existing = state
            .task_lists_by_conversation_id
            .get(&snapshot.conversation_id)
            .cloned()
            .or_else(|| {
                if db_path.as_os_str().is_empty() {
                    None
                } else {
                    get_task_list_db(&db_path, &snapshot.conversation_id).ok().flatten()
                }
            });

        let base = existing.unwrap_or(TaskList {
            id: id("tasklist"),
            conversation_id: snapshot.conversation_id.clone(),
            title: None,
            status: "active".into(),
            last_run_id: snapshot.run_id.clone(),
            created_at: timestamp.clone(),
            updated_at: timestamp.clone(),
            items: Vec::new(),
        });

        let items = input
            .items
            .into_iter()
            .filter_map(|item| {
                let content = item.content.trim();
                if content.is_empty() {
                    return None;
                }
                let existing_item = base.items.iter().find(|existing| {
                    item.id
                        .as_ref()
                        .is_some_and(|incoming_id| incoming_id == &existing.id)
                });
                Some(TaskItem {
                    id: item
                        .id
                        .unwrap_or_else(|| existing_item.map(|value| value.id.clone()).unwrap_or_else(|| id("task"))),
                    task_list_id: base.id.clone(),
                    conversation_id: snapshot.conversation_id.clone(),
                    content: content.to_string(),
                    status: normalize_task_item_status(&item.status).into(),
                    position: item.position.max(0),
                    created_at: existing_item
                        .map(|value| value.created_at.clone())
                        .unwrap_or_else(|| timestamp.clone()),
                    updated_at: timestamp.clone(),
                })
            })
            .collect::<Vec<_>>();

        if items.is_empty() {
            write_debug_log(
                &state.log_path,
                "tasklist.skipped_empty",
                json!({
                    "conversationId": &snapshot.conversation_id,
                    "conversationTitle": &snapshot.conversation_title,
                    "runId": &snapshot.run_id,
                }),
            );
            return Ok(None);
        }

        let mut task_list = TaskList {
            id: base.id.clone(),
            conversation_id: snapshot.conversation_id.clone(),
            title: input
                .title
                .map(|title| title.trim().to_string())
                .filter(|title| !title.is_empty())
                .or(base.title.clone())
                .or_else(|| Some(format!("{} · 任务列表", snapshot.conversation_title.trim()))),
            status: "active".into(),
            last_run_id: snapshot.run_id.clone(),
            created_at: base.created_at.clone(),
            updated_at: timestamp.clone(),
            items,
        };
        task_list.items.sort_by_key(|item| item.position);
        state
            .task_lists_by_conversation_id
            .insert(snapshot.conversation_id.clone(), task_list.clone());
        if !db_path.as_os_str().is_empty() {
            insert_task_list_db(&db_path, &task_list)?;
        }
        task_list
    };

    emit_run_event(
        app,
        AppRunEvent {
            event_type: "tasklist.updated".into(),
            conversation_id: snapshot.conversation_id.clone(),
            run_id: snapshot.run_id.clone(),
            message_id: None,
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: Some(task_list.clone()),
            approval: None,
        },
    );
    Ok(Some(task_list))
}

impl<M> PromptHook<M> for RigRunHook
where
    M: CompletionModel,
{
    fn on_completion_call(
        &self,
        _prompt: &RigMessage,
        _history: &[RigMessage],
    ) -> impl Future<Output = HookAction> + Send {
        async { HookAction::cont() }
    }

    fn on_text_delta(
        &self,
        text_delta: &str,
        _aggregated_text: &str,
    ) -> impl Future<Output = HookAction> + Send {
        let hook = self.clone();
        let delta = text_delta.to_string();
        async move {
            let message_id = {
                let needs_followup = {
                    let state = hook.hook_state.lock().await;
                    state.needs_followup_message
                };
                if needs_followup {
                    let current_id = {
                        let state = hook.hook_state.lock().await;
                        state.current_assistant_message_id.clone()
                    };
                    let mut ctx = run_context_from_snapshot(&hook.ctx, current_id);
                    if let Err(error) =
                        create_assistant_followup_message(&hook.app, &hook.state, &mut ctx).await
                    {
                        return HookAction::terminate(error);
                    }
                    let mut state = hook.hook_state.lock().await;
                    state.current_assistant_message_id = ctx.assistant_message_id;
                    state.current_assistant_has_text = false;
                    state.current_turn_closed_for_tools = false;
                    state.needs_followup_message = false;
                }
                let mut state = hook.hook_state.lock().await;
                state.current_assistant_has_text = true;
                state.current_assistant_message_id.clone()
            };
            if let Err(error) = emit_delta(
                &hook.app,
                &hook.state,
                &hook.ctx.run_id,
                &hook.ctx.conversation_id,
                &message_id,
                &delta,
            )
            .await
            {
                return HookAction::terminate(error);
            }
            HookAction::cont()
        }
    }

    fn on_tool_call(
        &self,
        tool_name: &str,
        tool_call_id: Option<String>,
        internal_call_id: &str,
        args: &str,
    ) -> impl Future<Output = ToolCallHookAction> + Send {
        let hook = self.clone();
        let tool_name = tool_name.to_string();
        let tool_call_id = tool_call_id.unwrap_or_else(|| internal_call_id.to_string());
        let internal_call_id = internal_call_id.to_string();
        let args = args.to_string();
        async move {
            let needs_followup = {
                let state = hook.hook_state.lock().await;
                state.needs_followup_message
            };
            if needs_followup {
                let current_id = {
                    let state = hook.hook_state.lock().await;
                    state.current_assistant_message_id.clone()
                };
                let mut ctx = run_context_from_snapshot(&hook.ctx, current_id);
                if let Err(error) =
                    create_assistant_followup_message(&hook.app, &hook.state, &mut ctx).await
                {
                    return ToolCallHookAction::terminate(error);
                }
                let mut state = hook.hook_state.lock().await;
                state.current_assistant_message_id = ctx.assistant_message_id;
                state.current_assistant_has_text = false;
                state.current_turn_closed_for_tools = false;
                state.needs_followup_message = false;
            }

            if tool_name == "update_task_list" {
                return ToolCallHookAction::cont();
            }

            let Some(tool) = hook
                .tools
                .iter()
                .find(|tool| exposed_tool_name(&tool.server_id, &tool.tool_name) == tool_name)
                .cloned()
            else {
                return ToolCallHookAction::skip(format!("Tool '{tool_name}' is not available."));
            };

            let (message_id, needs_close, has_text) = {
                let state = hook.hook_state.lock().await;
                (
                    state.current_assistant_message_id.clone(),
                    !state.current_turn_closed_for_tools,
                    state.current_assistant_has_text,
                )
            };
            let ctx = run_context_from_snapshot(&hook.ctx, message_id.clone());
            write_app_debug_log(
                &hook.app,
                "tool.requested",
                json!({
                    "conversationId": &hook.ctx.conversation_id,
                    "conversationTitle": &hook.ctx.conversation_title,
                    "runId": &hook.ctx.run_id,
                    "messageId": &message_id,
                    "toolCallId": &tool_call_id,
                    "internalCallId": &internal_call_id,
                    "serverId": &tool.server_id,
                    "serverName": &tool.server_name,
                    "toolName": &tool.tool_name,
                    "exposedName": &tool_name,
                    "needsClose": needs_close,
                    "assistantHadText": has_text,
                    "argumentsLen": args.len(),
                    "argumentsPreview": preview(&args, 800),
                }),
            );

            if needs_close {
                if !has_text {
                    let fallback = "我先调用可用工具处理这一步。";
                    if let Err(error) = emit_delta(
                        &hook.app,
                        &hook.state,
                        &hook.ctx.run_id,
                        &hook.ctx.conversation_id,
                        &message_id,
                        fallback,
                    )
                    .await
                    {
                        return ToolCallHookAction::terminate(error);
                    }
                }
                if let Err(error) = mark_assistant_turn_done(&hook.app, &hook.state, &ctx).await {
                    return ToolCallHookAction::terminate(error);
                }
                let mut state = hook.hook_state.lock().await;
                state.current_assistant_has_text = true;
                state.current_turn_closed_for_tools = true;
                state.needs_followup_message = true;
            }

            let arguments = serde_json::from_str::<Value>(&args).unwrap_or_else(|_| json!({}));
            let timestamp = now();
            let mut stored_tool_call = ToolCall {
                id: tool_call_id,
                run_id: hook.ctx.run_id.clone(),
                conversation_id: hook.ctx.conversation_id.clone(),
                message_id,
                server_id: tool.server_id.clone(),
                server_name: tool.server_name.clone(),
                tool_name: tool.tool_name.clone(),
                status: "running".into(),
                arguments: arguments.clone(),
                result: None,
                error: None,
                approval_id: None,
                approval_status: None,
                created_at: timestamp.clone(),
                updated_at: timestamp,
            };

            if let Some(reason) = tool_needs_approval(&tool.summary) {
                match wait_for_tool_approval(
                    &hook.app,
                    &hook.state,
                    &ctx,
                    &mut stored_tool_call,
                    &tool,
                    arguments,
                    reason,
                )
                .await
                {
                    Ok(true) => {}
                    Ok(false) => {
                        if stored_tool_call.status == "cancelled" {
                            stored_tool_call.approval_status = Some("cancelled".into());
                            stored_tool_call.result = Some("Tool call cancelled.".into());
                        } else {
                            stored_tool_call.status = "done".into();
                            stored_tool_call.result = Some("Tool call denied by user.".into());
                        }
                        stored_tool_call.updated_at = now();
                        let _ = persist_tool_call_update(
                            &hook.app,
                            &hook.state,
                            &ctx,
                            &stored_tool_call,
                            "tool.finished",
                        )
                        .await;
                        if stored_tool_call.status == "cancelled" {
                            return ToolCallHookAction::skip("Tool call cancelled.");
                        }
                        return ToolCallHookAction::skip("Tool call denied by user.");
                    }
                    Err(error) => {
                        stored_tool_call.status = "error".into();
                        stored_tool_call.error = Some(error.clone());
                        stored_tool_call.updated_at = now();
                        let _ = persist_tool_call_update(
                            &hook.app,
                            &hook.state,
                            &ctx,
                            &stored_tool_call,
                            "tool.finished",
                        )
                        .await;
                        return ToolCallHookAction::skip(format!("Tool approval failed: {error}"));
                    }
                }
            } else if let Err(error) = persist_tool_call_update(
                &hook.app,
                &hook.state,
                &ctx,
                &stored_tool_call,
                "tool.started",
            )
            .await
            {
                return ToolCallHookAction::terminate(error);
            }

            let mut state = hook.hook_state.lock().await;
            state
                .tool_calls_by_internal_id
                .insert(internal_call_id, stored_tool_call);
            ToolCallHookAction::cont()
        }
    }

    fn on_tool_result(
        &self,
        _tool_name: &str,
        _tool_call_id: Option<String>,
        internal_call_id: &str,
        _args: &str,
        result: &str,
    ) -> impl Future<Output = HookAction> + Send {
        let hook = self.clone();
        let internal_call_id = internal_call_id.to_string();
        let result = result.to_string();
        async move {
            let mut stored_tool_call = {
                let mut state = hook.hook_state.lock().await;
                state.tool_calls_by_internal_id.remove(&internal_call_id)
            };
            let Some(mut stored_tool_call) = stored_tool_call.take() else {
                return HookAction::cont();
            };
            let ctx = run_context_from_snapshot(&hook.ctx, stored_tool_call.message_id.clone());
            let is_error = result.starts_with("MCP tool ") && result.contains(" failed:");
            stored_tool_call.status = if is_error { "error" } else { "done" }.into();
            if is_error {
                stored_tool_call.error = Some(result.clone());
            } else {
                stored_tool_call.result = Some(result.chars().take(24_000).collect());
            }
            stored_tool_call.updated_at = now();
            write_app_debug_log(
                &hook.app,
                "tool.result",
                json!({
                    "conversationId": &hook.ctx.conversation_id,
                    "conversationTitle": &hook.ctx.conversation_title,
                    "runId": &hook.ctx.run_id,
                    "messageId": &stored_tool_call.message_id,
                    "toolCallId": &stored_tool_call.id,
                    "serverId": &stored_tool_call.server_id,
                    "serverName": &stored_tool_call.server_name,
                    "toolName": &stored_tool_call.tool_name,
                    "status": &stored_tool_call.status,
                    "resultLen": result.len(),
                    "resultPreview": preview(&result, 1200),
                }),
            );
            if let Err(error) = persist_tool_call_update(
                &hook.app,
                &hook.state,
                &ctx,
                &stored_tool_call,
                "tool.finished",
            )
            .await
            {
                return HookAction::terminate(error);
            }
            HookAction::cont()
        }
    }

    fn on_tool_call_delta(
        &self,
        _tool_call_id: &str,
        _internal_call_id: &str,
        _tool_name: Option<&str>,
        _tool_call_delta: &str,
    ) -> impl Future<Output = HookAction> + Send {
        async { HookAction::cont() }
    }
}

async fn persist_tool_call_update(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContext,
    tool_call: &ToolCall,
    event_type: &str,
) -> Result<(), String> {
    let mut next_tool_call = tool_call.clone();
    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        if state
            .runs
            .get(&ctx.run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            next_tool_call.status = "cancelled".into();
            if next_tool_call.approval_status.as_deref() == Some("pending") {
                next_tool_call.approval_status = Some("cancelled".into());
            }
            next_tool_call.updated_at = now();
        }
        let calls = state
            .tool_calls
            .entry(ctx.conversation_id.clone())
            .or_default();
        if let Some(existing) = calls.iter_mut().find(|item| item.id == next_tool_call.id) {
            *existing = next_tool_call.clone();
        } else {
            calls.push(next_tool_call.clone());
        }
        if !db_path.as_os_str().is_empty() {
            insert_tool_call_db(&db_path, &next_tool_call)?;
        }
    }
    emit_run_event(
        app,
        AppRunEvent {
            event_type: event_type.into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(ctx.assistant_message_id.clone()),
            tool_call_id: Some(next_tool_call.id.clone()),
            delta: None,
            message: None,
            run: None,
            tool_call: Some(next_tool_call),
            task_list: None,
            approval: None,
        },
    );
    Ok(())
}

async fn mark_assistant_turn_done(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContext,
) -> Result<(), String> {
    let mut updated_message = None;
    let mut turn_done_log = None;
    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        let conversation_title = state
            .conversations
            .iter()
            .find(|item| item.id == ctx.conversation_id)
            .map(|item| item.title.clone())
            .unwrap_or_default();
        if state
            .runs
            .get(&ctx.run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            return Ok(());
        }
        if let Some(messages) = state.messages.get_mut(&ctx.conversation_id) {
            if let Some(message) = messages
                .iter_mut()
                .find(|item| item.id == ctx.assistant_message_id)
            {
                if message.status == "cancelled" {
                    return Ok(());
                }
                message.status = "done".into();
                updated_message = Some(message.clone());
                turn_done_log = Some((
                    log_path,
                    json!({
                        "conversationId": &ctx.conversation_id,
                        "conversationTitle": conversation_title,
                        "runId": &ctx.run_id,
                        "messageId": &ctx.assistant_message_id,
                        "messageContentLen": message.content.len(),
                    }),
                ));
                if !db_path.as_os_str().is_empty() {
                    insert_message_db(&db_path, message)?;
                }
            }
        }
    }
    if let Some((path, payload)) = turn_done_log {
        write_debug_log(&path, "message.turn.done", payload);
    }
    if let Some(message) = updated_message {
        emit_run_event(
            app,
            AppRunEvent {
                event_type: "message.updated".into(),
                conversation_id: ctx.conversation_id.clone(),
                run_id: ctx.run_id.clone(),
                message_id: Some(ctx.assistant_message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(message),
                run: None,
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
    Ok(())
}

async fn create_assistant_followup_message(
    app: &AppHandle,
    state: &AppState,
    ctx: &mut RunContext,
) -> Result<(), String> {
    let (created_message, updated_run, log_path, conversation_title) = {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        let conversation_title = state
            .conversations
            .iter()
            .find(|item| item.id == ctx.conversation_id)
            .map(|item| item.title.clone())
            .unwrap_or_default();
        let sequence = if db_path.as_os_str().is_empty() {
            state
                .messages
                .get(&ctx.conversation_id)
                .map(|messages| messages.len() as i64 + 1)
                .unwrap_or(1)
        } else {
            next_message_sequence_db(&db_path, &ctx.conversation_id)?
        };
        let message = Message {
            id: id("msg"),
            conversation_id: ctx.conversation_id.clone(),
            run_id: Some(ctx.run_id.clone()),
            sequence,
            role: "assistant".into(),
            content: String::new(),
            status: "streaming".into(),
            provider_id: ctx.provider_id.clone(),
            model_id: ctx.model_id.clone(),
            token_usage: None,
            error: None,
        };
        ctx.assistant_message_id = message.id.clone();
        state
            .messages
            .entry(ctx.conversation_id.clone())
            .or_default()
            .push(message.clone());
        let updated_run = if let Some(run) = state.runs.get_mut(&ctx.run_id) {
            run.current_assistant_message_id = Some(message.id.clone());
            run.updated_at = now();
            let run = run.clone();
            if !db_path.as_os_str().is_empty() {
                insert_run_db(&db_path, &run)?;
            }
            Some(run)
        } else {
            None
        };
        if !db_path.as_os_str().is_empty() {
            insert_message_db(&db_path, &message)?;
        }
        (message, updated_run, log_path, conversation_title)
    };

    write_debug_log(
        &log_path,
        "message.followup.created",
        json!({
            "conversationId": &ctx.conversation_id,
            "conversationTitle": conversation_title,
            "runId": &ctx.run_id,
            "messageId": &created_message.id,
        }),
    );
    if let Some(run) = updated_run {
        emit_run_event(
            app,
            AppRunEvent {
                event_type: "run.updated".into(),
                conversation_id: ctx.conversation_id.clone(),
                run_id: ctx.run_id.clone(),
                message_id: Some(ctx.assistant_message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run),
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "message.created".into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(created_message.id.clone()),
            tool_call_id: None,
            delta: None,
            message: Some(created_message),
            run: None,
            tool_call: None,
            task_list: None,
            approval: None,
        },
    );
    Ok(())
}

async fn wait_for_tool_approval(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContext,
    tool_call: &mut ToolCall,
    tool: &McpRuntimeTool,
    arguments: Value,
    reason: String,
) -> Result<bool, String> {
    let approval_id = id("approval");
    let (sender, receiver) = oneshot::channel();
    {
        let mut state = state.lock().await;
        if state
            .runs
            .get(&ctx.run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            tool_call.status = "cancelled".into();
            tool_call.approval_status = Some("cancelled".into());
            tool_call.updated_at = now();
            return Ok(false);
        }
        state.mcp_tool_approvals.insert(approval_id.clone(), sender);
        let db_path = state.db_path.clone();
        tool_call.status = "waitingApproval".into();
        tool_call.approval_id = Some(approval_id.clone());
        tool_call.approval_status = Some("pending".into());
        tool_call.updated_at = now();
        state
            .tool_calls
            .entry(ctx.conversation_id.clone())
            .or_default()
            .push(tool_call.clone());
        if let Some(run) = state.runs.get_mut(&ctx.run_id) {
            run.status = "waitingApproval".into();
            run.updated_at = now();
            if !db_path.as_os_str().is_empty() {
                let _ = insert_run_db(&db_path, run);
            }
            emit_run_event(
                app,
                AppRunEvent {
                    event_type: "run.updated".into(),
                    conversation_id: ctx.conversation_id.clone(),
                    run_id: ctx.run_id.clone(),
                    message_id: Some(ctx.assistant_message_id.clone()),
                    tool_call_id: None,
                    delta: None,
                    message: None,
                    run: Some(run.clone()),
                    tool_call: None,
                    task_list: None,
                    approval: None,
                },
            );
        }
        if !db_path.as_os_str().is_empty() {
            insert_tool_call_db(&db_path, tool_call)?;
        }
    }
    let approval = McpToolApprovalEvent {
        approval_id: approval_id.clone(),
        run_id: ctx.run_id.clone(),
        conversation_id: ctx.conversation_id.clone(),
        message_id: ctx.assistant_message_id.clone(),
        tool_call_id: tool_call.id.clone(),
        server_id: tool.server_id.clone(),
        server_name: tool.server_name.clone(),
        tool_name: tool.tool_name.clone(),
        arguments,
        reason,
    };
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "approval.requested".into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(ctx.assistant_message_id.clone()),
            tool_call_id: Some(tool_call.id.clone()),
            delta: None,
            message: None,
            run: None,
            tool_call: Some(tool_call.clone()),
            task_list: None,
            approval: Some(approval),
        },
    );

    let approved = tokio::time::timeout(Duration::from_secs(120), receiver)
        .await
        .map_err(|_| "Tool approval timed out.".to_string())?
        .map_err(|_| "Tool approval channel closed.".to_string())?;
    let mut state = state.lock().await;
    state.mcp_tool_approvals.remove(&approval_id);
    let db_path = state.db_path.clone();
    let run_cancelled = state
        .runs
        .get(&ctx.run_id)
        .is_some_and(|run| run.status == "cancelled");
    if run_cancelled {
        tool_call.approval_status = Some("cancelled".into());
        tool_call.status = "cancelled".into();
        tool_call.updated_at = now();
        if let Some(calls) = state.tool_calls.get_mut(&ctx.conversation_id) {
            if let Some(existing) = calls.iter_mut().find(|item| item.id == tool_call.id) {
                *existing = tool_call.clone();
            }
        }
        if !db_path.as_os_str().is_empty() {
            insert_tool_call_db(&db_path, tool_call)?;
        }
        emit_run_event(
            app,
            AppRunEvent {
                event_type: "approval.resolved".into(),
                conversation_id: ctx.conversation_id.clone(),
                run_id: ctx.run_id.clone(),
                message_id: Some(ctx.assistant_message_id.clone()),
                tool_call_id: Some(tool_call.id.clone()),
                delta: None,
                message: None,
                run: state.runs.get(&ctx.run_id).cloned(),
                tool_call: Some(tool_call.clone()),
                task_list: None,
                approval: None,
            },
        );
        return Ok(false);
    }
    tool_call.approval_status = Some(if approved { "approved" } else { "rejected" }.into());
    tool_call.status = if approved { "running" } else { "done" }.into();
    tool_call.updated_at = now();
    if let Some(calls) = state.tool_calls.get_mut(&ctx.conversation_id) {
        if let Some(existing) = calls.iter_mut().find(|item| item.id == tool_call.id) {
            *existing = tool_call.clone();
        }
    }
    if let Some(run) = state.runs.get_mut(&ctx.run_id) {
        run.status = "running".into();
        run.updated_at = now();
        if !db_path.as_os_str().is_empty() {
            let _ = insert_run_db(&db_path, run);
        }
    }
    if !db_path.as_os_str().is_empty() {
        insert_tool_call_db(&db_path, tool_call)?;
    }
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "approval.resolved".into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(ctx.assistant_message_id.clone()),
            tool_call_id: Some(tool_call.id.clone()),
            delta: None,
            message: None,
            run: state.runs.get(&ctx.run_id).cloned(),
            tool_call: Some(tool_call.clone()),
            task_list: None,
            approval: None,
        },
    );
    Ok(approved)
}

async fn stream_rig_openai_compatible(
    app: AppHandle,
    state: AppState,
    run_id: String,
    conversation_id: String,
    message_id: String,
    provider: ProviderConfig,
    api_key: String,
    model_id: String,
    conversation_title: String,
    quick_panel_mcp_enabled: Option<bool>,
    history: Vec<Message>,
    system_prompt: Option<String>,
    temperature: f32,
    _top_p: Option<f32>,
    max_tokens: Option<u32>,
    prompt: String,
) -> Result<(), String> {
    if !is_openai_compatible_provider(&provider) {
        return Err(format!(
            "Provider '{}' is not supported by the Rig OpenAI-compatible path yet.",
            provider.label
        ));
    }

    let client = openai::CompletionsClient::builder()
        .api_key(&api_key)
        .base_url(&provider_base_url(&provider))
        .build()
        .map_err(|error| format!("Failed to initialize Rig OpenAI-compatible client: {error}"))?;

    let snapshot = RunContextSnapshot {
        run_id: run_id.clone(),
        conversation_id: conversation_id.clone(),
        provider_id: provider.id.clone(),
        model_id: model_id.clone(),
        conversation_title,
    };
    let tool_server_handle = ToolServer::new().run();
    let mcp_tools = collect_enabled_mcp_tools(&state, quick_panel_mcp_enabled).await;
    let disable_thinking = should_disable_thinking_for_provider_model(&provider, &model_id);
    let effective_temperature =
        normalize_temperature_for_provider_model(&provider, &model_id, temperature, disable_thinking);
    write_app_debug_log(
        &app,
        "model.stream.prepare",
        json!({
            "conversationId": &snapshot.conversation_id,
            "conversationTitle": &snapshot.conversation_title,
            "runId": &snapshot.run_id,
            "providerId": &provider.id,
            "providerLabel": &provider.label,
            "modelId": &model_id,
            "quickPanelMcpEnabled": quick_panel_mcp_enabled,
            "historyLen": history.len(),
            "mcpToolCount": mcp_tools.len(),
            "requestedTemperature": temperature,
            "effectiveTemperature": effective_temperature,
            "disableThinking": disable_thinking,
            "promptLen": prompt.len(),
            "promptPreview": preview(&prompt, 500),
        }),
    );
    for tool in &mcp_tools {
        let exposed_name = exposed_tool_name(&tool.server_id, &tool.tool_name);
        tool_server_handle
            .add_tool(McpRigTool {
                state: state.clone(),
                ctx: snapshot.clone(),
                exposed_name,
                tool: tool.clone(),
            })
            .await
            .map_err(|error| format!("Failed to register MCP tool with Rig: {error}"))?;
    }
    tool_server_handle
        .add_tool(TaskListRigTool {
            app: app.clone(),
            state: state.clone(),
            ctx: snapshot.clone(),
        })
        .await
        .map_err(|error| format!("Failed to register TaskList tool with Rig: {error}"))?;
    let hook_state = Arc::new(Mutex::new(RigHookState {
        current_assistant_message_id: message_id.clone(),
        ..RigHookState::default()
    }));
    let hook = RigRunHook {
        app: app.clone(),
        state: state.clone(),
        ctx: snapshot.clone(),
        hook_state,
        tools: mcp_tools,
    };

    let mut builder = client
        .agent(model_id.clone())
        .preamble(&tool_use_system_prompt(system_prompt))
        .temperature(effective_temperature as f64)
        .default_max_turns(6);
    if let Some(max_tokens) = max_tokens {
        builder = builder.max_tokens(max_tokens as u64);
    }
    if disable_thinking {
        builder = builder.additional_params(json!({
            "thinking": {
                "type": "disabled",
            },
        }));
    }
    let agent = builder
        .hook(hook)
        .tool_server_handle(tool_server_handle)
        .build();

    let rig_history = history
        .into_iter()
        .filter(|message| message.run_id.as_deref() != Some(run_id.as_str()))
        .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
        .filter(|message| !message.content.trim().is_empty())
        .map(|message| {
            if message.role == "assistant" {
                RigMessage::assistant(message.content)
            } else {
                RigMessage::user(message.content)
            }
        })
        .collect::<Vec<_>>();

    write_app_debug_log(
        &app,
        "model.stream.request",
        json!({
            "conversationId": &snapshot.conversation_id,
            "conversationTitle": &snapshot.conversation_title,
            "runId": &snapshot.run_id,
            "providerId": &provider.id,
            "providerLabel": &provider.label,
            "modelId": &model_id,
            "rigHistoryLen": rig_history.len(),
            "requestedTemperature": temperature,
            "effectiveTemperature": effective_temperature,
            "disableThinking": disable_thinking,
            "maxTurns": 6,
        }),
    );
    let mut stream = agent
        .stream_chat(RigMessage::user(prompt), rig_history)
        .multi_turn(6)
        .await;
    write_app_debug_log(
        &app,
        "model.stream.opened",
        json!({
            "conversationId": &snapshot.conversation_id,
            "conversationTitle": &snapshot.conversation_title,
            "runId": &snapshot.run_id,
            "providerId": &provider.id,
            "providerLabel": &provider.label,
            "modelId": &model_id,
        }),
    );

    let mut token_usage = 0_u32;
    let mut final_message_id = message_id.clone();
    while let Some(item) = stream.next().await {
        match item {
            Ok(MultiTurnStreamItem::<
                openai::completion::streaming::StreamingCompletionResponse,
            >::FinalResponse(response)) => {
                token_usage = response.usage().total_tokens as u32;
                write_app_debug_log(
                    &app,
                    "model.final_response",
                    json!({
                        "conversationId": &snapshot.conversation_id,
                        "conversationTitle": &snapshot.conversation_title,
                        "runId": &snapshot.run_id,
                        "providerId": &provider.id,
                        "providerLabel": &provider.label,
                        "modelId": &model_id,
                        "tokenUsage": token_usage,
                    }),
                );
            }
            Ok(_) => {}
            Err(error) => {
                let error = format!("Rig agent stream failed: {error}");
                write_app_debug_log(
                    &app,
                    "model.stream.error",
                    json!({
                        "conversationId": &snapshot.conversation_id,
                        "conversationTitle": &snapshot.conversation_title,
                        "runId": &snapshot.run_id,
                        "providerId": &provider.id,
                        "providerLabel": &provider.label,
                        "modelId": &model_id,
                        "error": &error,
                    }),
                );
                return Err(error);
            }
        }
    }

    let mut final_message_content_len = 0_usize;
    {
        let state = state.lock().await;
        if let Some(run) = state.runs.get(&run_id) {
            if let Some(message_id) = &run.current_assistant_message_id {
                final_message_id = message_id.clone();
            }
        }
        if let Some(messages) = state.messages.get(&conversation_id) {
            if let Some(message) = messages.iter().find(|item| item.id == final_message_id) {
                final_message_content_len = message.content.len();
            }
        }
    }
    write_app_debug_log(
        &app,
        "model.stream.end",
        json!({
            "conversationId": &snapshot.conversation_id,
            "conversationTitle": &snapshot.conversation_title,
            "runId": &snapshot.run_id,
            "providerId": &provider.id,
            "providerLabel": &provider.label,
            "modelId": &model_id,
            "finalMessageId": &final_message_id,
            "finalMessageContentLen": final_message_content_len,
            "tokenUsage": token_usage,
        }),
    );
    mark_stream_done(
        app,
        state,
        run_id,
        conversation_id,
        final_message_id,
        token_usage,
    )
    .await;
    Ok(())
}

async fn emit_delta(
    app: &AppHandle,
    state: &AppState,
    run_id: &str,
    conversation_id: &str,
    message_id: &str,
    delta: &str,
) -> Result<(), String> {
    let mut updated_message = None;
    let mut delta_log = None;
    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        let conversation_title = state
            .conversations
            .iter()
            .find(|item| item.id == conversation_id)
            .map(|item| item.title.clone())
            .unwrap_or_default();
        if state
            .runs
            .get(run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            return Ok(());
        }
        if let Some(messages) = state.messages.get_mut(conversation_id) {
            if let Some(message) = messages.iter_mut().find(|item| item.id == message_id) {
                if message.status == "cancelled" {
                    return Ok(());
                }
                message.content.push_str(delta);
                message.status = "streaming".into();
                updated_message = Some(message.clone());
                delta_log = Some((
                    log_path,
                    json!({
                        "conversationId": conversation_id,
                        "conversationTitle": conversation_title,
                        "runId": run_id,
                        "messageId": message_id,
                        "deltaLen": delta.len(),
                        "deltaPreview": preview(delta, 160),
                        "messageContentLen": message.content.len(),
                    }),
                ));
                if !db_path.as_os_str().is_empty() {
                    insert_message_db(&db_path, message)?;
                }
            }
        }
    }

    if let Some((path, payload)) = delta_log {
        write_debug_log(&path, "message.delta", payload);
    }
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "message.delta".into(),
            conversation_id: conversation_id.to_string(),
            run_id: run_id.to_string(),
            message_id: Some(message_id.to_string()),
            tool_call_id: None,
            delta: Some(delta.to_string()),
            message: updated_message,
            run: None,
            tool_call: None,
            task_list: None,
            approval: None,
        },
    );
    Ok(())
}

async fn mark_stream_done(
    app: AppHandle,
    state: AppState,
    run_id: String,
    conversation_id: String,
    message_id: String,
    token_usage: u32,
) {
    let mut updated_messages = Vec::new();
    let mut updated_run = None;
    let mut should_return = false;
    let done_log;
    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        let conversation_title = state
            .conversations
            .iter()
            .find(|item| item.id == conversation_id)
            .map(|item| item.title.clone())
            .unwrap_or_default();
        if state
            .runs
            .get(&run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            state.active_runs.remove(&run_id);
            should_return = true;
            done_log = Some((
                log_path,
                "run.done.skipped_cancelled",
                json!({
                    "conversationId": &conversation_id,
                    "conversationTitle": conversation_title,
                    "runId": &run_id,
                    "messageId": &message_id,
                    "tokenUsage": token_usage,
                }),
            ));
        } else {
            if let Some(messages) = state.messages.get_mut(&conversation_id) {
                for message in messages.iter_mut() {
                    if message.run_id.as_deref() != Some(run_id.as_str())
                        || message.role != "assistant"
                        || message.status != "streaming"
                    {
                        continue;
                    }
                    message.status = "done".into();
                    if message.id == message_id {
                        message.token_usage = Some(token_usage);
                    }
                    updated_messages.push(message.clone());
                    if !db_path.as_os_str().is_empty() {
                        let _ = insert_message_db(&db_path, message);
                    }
                }
            }
            if let Some(run) = state.runs.get_mut(&run_id) {
                run.status = "done".into();
                run.updated_at = now();
                updated_run = Some(run.clone());
                if !db_path.as_os_str().is_empty() {
                    let _ = insert_run_db(&db_path, run);
                }
            }
            state.active_runs.remove(&run_id);
            done_log = Some((
                log_path,
                "run.done",
                json!({
                    "conversationId": &conversation_id,
                    "conversationTitle": conversation_title,
                    "runId": &run_id,
                    "messageId": &message_id,
                    "tokenUsage": token_usage,
                    "updatedMessages": updated_messages.len(),
                    "updatedRun": updated_run.is_some(),
                }),
            ));
        }
    }
    if let Some((path, event, payload)) = done_log {
        write_debug_log(&path, event, payload);
    }
    if should_return {
        return;
    }
    for updated_message in updated_messages {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "message.updated".into(),
                conversation_id: conversation_id.clone(),
                run_id: run_id.clone(),
                message_id: Some(updated_message.id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(updated_message),
                run: None,
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
    if let Some(run) = updated_run {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "run.finished".into(),
                conversation_id,
                run_id,
                message_id: Some(message_id),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run),
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
}

async fn mark_stream_error(
    app: AppHandle,
    state: AppState,
    run_id: String,
    conversation_id: String,
    message_id: String,
    error: String,
) {
    let mut updated_message = None;
    let mut updated_run = None;
    let mut should_return = false;
    let error_log;
    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        let conversation_title = state
            .conversations
            .iter()
            .find(|item| item.id == conversation_id)
            .map(|item| item.title.clone())
            .unwrap_or_default();
        if state
            .runs
            .get(&run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            state.active_runs.remove(&run_id);
            should_return = true;
            error_log = Some((
                log_path,
                "run.error.skipped_cancelled",
                json!({
                    "conversationId": &conversation_id,
                    "conversationTitle": conversation_title,
                    "runId": &run_id,
                    "messageId": &message_id,
                    "error": &error,
                }),
            ));
        } else {
            if let Some(messages) = state.messages.get_mut(&conversation_id) {
                if let Some(message) = messages.iter_mut().find(|item| item.id == message_id) {
                    message.status = "error".into();
                    if message.content.trim().is_empty() {
                        message.content = error.clone();
                    }
                    message.error = Some(error.clone());
                    updated_message = Some(message.clone());
                    if !db_path.as_os_str().is_empty() {
                        let _ = insert_message_db(&db_path, message);
                    }
                }
            }
            if let Some(run) = state.runs.get_mut(&run_id) {
                run.status = "error".into();
                run.updated_at = now();
                run.error = Some(error.clone());
                updated_run = Some(run.clone());
                if !db_path.as_os_str().is_empty() {
                    let _ = insert_run_db(&db_path, run);
                }
            }
            state.active_runs.remove(&run_id);
            error_log = Some((
                log_path,
                "run.error",
                json!({
                    "conversationId": &conversation_id,
                    "conversationTitle": conversation_title,
                    "runId": &run_id,
                    "messageId": &message_id,
                    "messageUpdated": updated_message.is_some(),
                    "runUpdated": updated_run.is_some(),
                    "error": &error,
                }),
            ));
        }
    }
    if let Some((path, event, payload)) = error_log {
        write_debug_log(&path, event, payload);
    }
    if should_return {
        return;
    }
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "message.updated".into(),
            conversation_id: conversation_id.clone(),
            run_id: run_id.clone(),
            message_id: Some(message_id.clone()),
            tool_call_id: None,
            delta: None,
            message: updated_message,
            run: None,
            tool_call: None,
            task_list: None,
            approval: None,
        },
    );
    if let Some(run) = updated_run {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "run.finished".into(),
                conversation_id,
                run_id,
                message_id: Some(message_id),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run),
                tool_call: None,
                task_list: None,
                approval: None,
            },
        );
    }
}

#[tauri::command]
async fn mcp_server_list(state: State<'_, AppState>) -> Result<Vec<McpServerConfig>, String> {
    let mut servers = state.lock().await.mcp_servers.clone();
    servers.reverse();
    Ok(servers)
}

#[tauri::command]
async fn mcp_server_save(
    payload: McpServerConfig,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<McpServerConfig, String> {
    let mut server = normalize_mcp_server(payload);
    let should_start = server.enabled;
    let saved = {
        let mut state = state.lock().await;
        if let Some(existing) = state
            .mcp_servers
            .iter_mut()
            .find(|item| item.id == server.id)
        {
            server.status = existing.status.clone();
            server.tools = existing.tools.clone();
            server.resources = existing.resources.clone();
            server.prompts = existing.prompts.clone();
            *existing = server.clone();
        } else {
            state.mcp_servers.push(server.clone());
        }
        save_mcp_servers_to_disk(&app, &state.mcp_servers)?;
        server.clone()
    };
    if should_start {
        match mcp_server_start_inner(app.clone(), state.inner().clone(), saved.id.clone()).await {
            Ok(server) => {
                let state = state.lock().await;
                save_mcp_servers_to_disk(&app, &state.mcp_servers)?;
                Ok(server)
            }
            Err(error) => {
                let mut state = state.lock().await;
                let mut failed = saved.clone();
                if let Some(server) = state
                    .mcp_servers
                    .iter_mut()
                    .find(|item| item.id == saved.id)
                {
                    server.enabled = false;
                    server.status = "error".into();
                    server.last_error = Some(error.clone());
                    failed = server.clone();
                }
                save_mcp_servers_to_disk(&app, &state.mcp_servers)?;
                let _ = app.emit("mcp://status-changed", mcp_status_event(&failed));
                Ok(failed)
            }
        }
    } else {
        mcp_server_stop_inner(app.clone(), state.inner().clone(), saved.id.clone()).await
    }
}

#[tauri::command]
async fn mcp_server_delete(
    server_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _ = mcp_server_stop_inner(app.clone(), state.inner().clone(), server_id.clone()).await;
    let mut state = state.lock().await;
    state.mcp_servers.retain(|server| server.id != server_id);
    save_mcp_servers_to_disk(&app, &state.mcp_servers)
}

#[tauri::command]
async fn mcp_server_start(
    server_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<McpServerConfig, String> {
    let result =
        mcp_server_start_inner(app.clone(), state.inner().clone(), server_id.clone()).await;
    let state_guard = state.lock().await;
    save_mcp_servers_to_disk(&app, &state_guard.mcp_servers)?;
    drop(state_guard);
    result
}

#[tauri::command]
async fn mcp_server_stop(
    server_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<McpServerConfig, String> {
    let result = mcp_server_stop_inner(app.clone(), state.inner().clone(), server_id).await;
    let state_guard = state.lock().await;
    save_mcp_servers_to_disk(&app, &state_guard.mcp_servers)?;
    drop(state_guard);
    result
}

#[tauri::command]
async fn mcp_server_refresh_capabilities(
    server_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<McpServerConfig, String> {
    let client = {
        let state = state.lock().await;
        state
            .mcp_clients
            .get(&server_id)
            .map(|entry| entry.client.clone())
            .ok_or_else(|| "MCP server is not running".to_string())?
    };
    let (tools, resources, prompts) = discover_mcp_capabilities(&client).await?;
    let saved = {
        let mut state = state.lock().await;
        let server = state
            .mcp_servers
            .iter_mut()
            .find(|item| item.id == server_id)
            .ok_or_else(|| "MCP server not found".to_string())?;
        server.tools = tools;
        server.resources = resources;
        server.prompts = prompts;
        server.last_error = None;
        let saved = server.clone();
        save_mcp_servers_to_disk(&app, &state.mcp_servers)?;
        saved
    };
    let _ = app.emit("mcp://capabilities-changed", saved.clone());
    Ok(saved)
}

#[tauri::command]
async fn mcp_resource_read(
    server_id: String,
    uri: String,
    state: State<'_, AppState>,
) -> Result<Value, String> {
    let client = {
        let state = state.lock().await;
        state
            .mcp_clients
            .get(&server_id)
            .map(|entry| entry.client.clone())
            .ok_or_else(|| "MCP server is not running".to_string())?
    };
    let client = client.lock().await;
    let result = client
        .read_resource(ReadResourceRequestParams::new(uri))
        .await
        .map_err(|error| format!("Failed to read MCP resource: {error}"))?;
    serde_json::to_value(result).map_err(|error| format!("Failed to encode MCP resource: {error}"))
}

#[tauri::command]
async fn mcp_prompt_get(
    server_id: String,
    name: String,
    args: Value,
    state: State<'_, AppState>,
) -> Result<Value, String> {
    let client = {
        let state = state.lock().await;
        state
            .mcp_clients
            .get(&server_id)
            .map(|entry| entry.client.clone())
            .ok_or_else(|| "MCP server is not running".to_string())?
    };
    let mut params = GetPromptRequestParams::new(name);
    if args.is_object() {
        params = params.with_arguments(to_json_object(args));
    }
    let client = client.lock().await;
    let result = client
        .get_prompt(params)
        .await
        .map_err(|error| format!("Failed to get MCP prompt: {error}"))?;
    serde_json::to_value(result).map_err(|error| format!("Failed to encode MCP prompt: {error}"))
}

#[tauri::command]
async fn mcp_tool_approval_respond(
    payload: McpToolApprovalPayload,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let sender = state
        .lock()
        .await
        .mcp_tool_approvals
        .remove(&payload.approval_id)
        .ok_or_else(|| "Tool approval request not found or already resolved".to_string())?;
    sender
        .send(payload.approved)
        .map_err(|_| "Tool approval receiver is no longer active".to_string())
}

#[tauri::command]
async fn mcp_profile_list(state: State<'_, AppState>) -> Result<Vec<McpProfile>, String> {
    Ok(state.lock().await.mcp_profiles.clone())
}

#[tauri::command]
async fn mcp_profile_save(
    payload: McpProfile,
    state: State<'_, AppState>,
) -> Result<McpProfile, String> {
    let mut state = state.lock().await;
    if let Some(existing) = state
        .mcp_profiles
        .iter_mut()
        .find(|item| item.id == payload.id)
    {
        *existing = payload.clone();
    } else {
        state.mcp_profiles.push(payload.clone());
    }
    Ok(payload)
}

#[tauri::command]
async fn app_show_main_window(
    payload: Option<ShowMainWindowPayload>,
    app: AppHandle,
) -> Result<(), String> {
    show_main_window(
        &app,
        payload
            .as_ref()
            .and_then(|value| value.conversation_id.as_deref()),
    );
    Ok(())
}

#[tauri::command]
async fn app_hide_quick_panel(app: AppHandle) -> Result<(), String> {
    hide_quick_panel_window(&app);
    Ok(())
}

pub fn run() {
    tauri::Builder::default()
        .on_menu_event(|app, event| match event.id().0.as_str() {
            MENU_SHOW_MAIN => show_main_window(app, None),
            MENU_QUIT => app.exit(0),
            id if id.starts_with(MENU_RECENT_PREFIX) => {
                let conversation_id = id.trim_start_matches(MENU_RECENT_PREFIX);
                if conversation_id != "empty" {
                    show_main_window(app, Some(conversation_id));
                }
            }
            _ => {}
        })
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, shortcut, event| {
                    if event.state == ShortcutState::Pressed && shortcut.key == Code::Space {
                        if let Some(window) = app.get_webview_window("quick-panel") {
                            if window.is_visible().unwrap_or(false) {
                                hide_quick_panel_window(app);
                            } else {
                                show_quick_panel_window(app);
                            }
                        }
                    }
                })
                .build(),
        )
        .plugin(tauri_plugin_clipboard_manager::init())
        .manage(seed_state())
        .setup(|app| {
            let app_handle = app.handle().clone();
            let (log_path, db_path) = {
                let state = app_handle.state::<AppState>();
                let mut state = state.blocking_lock();
                let db_path = database_path(&app_handle)?;
                let log_path = diagnostic_log_path(&app_handle)?;
                init_database(&db_path)?;
                state.db_path = db_path.clone();
                state.log_path = log_path.clone();
                state.providers = load_providers_from_disk(&app_handle)?;
                let stored_servers = load_mcp_servers_from_disk(&app_handle)?;
                if !stored_servers.is_empty() {
                    state.mcp_servers = stored_servers
                        .into_iter()
                        .map(normalize_mcp_server)
                        .collect();
                }
                let mut conversations = load_conversations_db(&db_path)?;
                if conversations.is_empty() {
                    for conversation in &state.conversations {
                        insert_conversation_db(&db_path, conversation)?;
                    }
                    conversations = load_conversations_db(&db_path)?;
                }
                mark_interrupted_runs_db(&db_path)?;
                state.conversations = conversations;
                state.messages.clear();
                state.runs.clear();
                state.tool_calls.clear();
                state.task_lists_by_conversation_id.clear();
                let conversation_ids = state
                    .conversations
                    .iter()
                    .map(|conversation| conversation.id.clone())
                    .collect::<Vec<_>>();
                for conversation_id in conversation_ids {
                    let messages = load_messages_db(&db_path, &conversation_id)?;
                    let runs = load_runs_db(&db_path, &conversation_id)?;
                    let tool_calls = load_tool_calls_db(&db_path, &conversation_id)?;
                    let task_list = get_task_list_db(&db_path, &conversation_id)?;
                    state.messages.insert(conversation_id.clone(), messages);
                    state.tool_calls.insert(conversation_id.clone(), tool_calls);
                    if let Some(task_list) = task_list {
                        state
                            .task_lists_by_conversation_id
                            .insert(conversation_id.clone(), task_list);
                    }
                    for run in runs {
                        state.runs.insert(run.id.clone(), run);
                    }
                }
                (log_path, db_path)
            };
            write_debug_log(
                &log_path,
                "app.setup",
                json!({
                    "logPath": log_path.to_string_lossy().to_string(),
                    "dbPath": db_path.to_string_lossy().to_string(),
                }),
            );
            {
                let state = app_handle.state::<AppState>();
                let state = state.blocking_lock();
                let tray_menu = build_tray_menu(&app_handle, &state.conversations)?;
                let tray_app = app_handle.clone();
                let mut tray = TrayIconBuilder::with_id(TRAY_ID)
                    .menu(&tray_menu)
                    .show_menu_on_left_click(false)
                    .on_tray_icon_event(move |_tray, event| {
                        if let TrayIconEvent::Click {
                            button: MouseButton::Left,
                            ..
                        } = event
                        {
                            show_main_window(&tray_app, None);
                        }
                    });
                if let Some(icon) = app.default_window_icon().cloned() {
                    tray = tray.icon(icon);
                }
                tray.build(&app_handle)
                    .map_err(|error| format!("Failed to build tray icon: {error}"))?;
            }
            // Intercept main close: hide instead of quit
            {
                let main = app.get_webview_window("main").expect("main window missing");
                let main_clone = main.clone();
                main.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        let _ = main_clone.hide();
                    }
                });
            }
            // Intercept quick-panel close: hide instead of destroy
            {
                let qp = app.get_webview_window("quick-panel").expect("quick-panel window missing");
                let app_handle = app.handle().clone();
                qp.on_window_event(move |event| match event {
                    WindowEvent::CloseRequested { api, .. } => {
                        api.prevent_close();
                        hide_quick_panel_window(&app_handle);
                    }
                    WindowEvent::Focused(false) => {
                        hide_quick_panel_window(&app_handle);
                    }
                    _ => {}
                });
            }

            // Register global shortcut: Cmd+Shift+Space toggles quick-panel
            app_handle
                .global_shortcut()
                .register("Super+Shift+Space")
                .expect("failed to register global shortcut");

            tauri::async_runtime::spawn(async move {
                let state = app_handle.state::<AppState>();
                let enabled_ids = {
                    let state = state.lock().await;
                    state
                        .mcp_servers
                        .iter()
                        .filter(|server| server.enabled)
                        .map(|server| server.id.clone())
                        .collect::<Vec<_>>()
                };
                for server_id in enabled_ids {
                    if let Err(error) = mcp_server_start_inner(
                        app_handle.clone(),
                        state.inner().clone(),
                        server_id.clone(),
                    )
                    .await
                    {
                        let mut state = state.lock().await;
                        if let Some(server) = state
                            .mcp_servers
                            .iter_mut()
                            .find(|item| item.id == server_id)
                        {
                            server.status = "error".into();
                            server.last_error = Some(error.clone());
                            let _ =
                                app_handle.emit("mcp://status-changed", mcp_status_event(server));
                        }
                    }
                }
                let _ =
                    app_handle.emit("mcp://status-changed", serde_json::json!({ "ready": true }));
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            provider_save_config,
            provider_list_configs,
            provider_validate_config,
            conversation_create,
            conversation_list,
            conversation_update,
            conversation_delete,
            message_list,
            conversation_runs,
            tool_call_list,
            task_list_get,
            chat_run_start,
            chat_run_cancel,
            chat_stream_start,
            chat_stream_cancel,
            mcp_server_save,
            mcp_server_delete,
            mcp_server_list,
            mcp_server_start,
            mcp_server_stop,
            mcp_server_refresh_capabilities,
            mcp_resource_read,
            mcp_prompt_get,
            mcp_tool_approval_respond,
            app_show_main_window,
            app_hide_quick_panel,
            mcp_profile_save,
            mcp_profile_list
        ])
        .build(tauri::generate_context!())
        .expect("error while building Tauri application")
        .run(|app, event| {
            if let RunEvent::Reopen {
                has_visible_windows,
                ..
            } = event
            {
                if !has_visible_windows {
                    show_main_window(app, None);
                }
            }
        });
}
