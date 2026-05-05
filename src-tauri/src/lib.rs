use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fs::{self, OpenOptions},
    future::Future,
    io::Write,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use chrono::Utc;
use futures_util::{
    future::{join_all, BoxFuture},
    FutureExt, StreamExt,
};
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
    #[serde(default)]
    model_configs: HashMap<String, ProviderModelConfig>,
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
    #[serde(default)]
    model_configs: HashMap<String, ProviderModelConfig>,
    enabled: bool,
    secret_ref: String,
    api_key: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProviderModelConfig {
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_model_mode")]
    default_mode: String,
    #[serde(default = "default_true")]
    normal_enabled: bool,
    #[serde(default)]
    thinking_enabled: bool,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default = "default_reserved_output_tokens")]
    reserved_output_tokens: u32,
    #[serde(default = "default_reserved_compression_tokens")]
    reserved_compression_tokens: u32,
    #[serde(default)]
    pricing: ModelPricing,
    #[serde(default = "default_pricing_source")]
    pricing_source: String,
    #[serde(default)]
    catalog_matched_model_id: Option<String>,
    #[serde(default)]
    catalog_match_status: Option<String>,
    #[serde(default)]
    normal: ProviderModelParams,
    #[serde(default)]
    thinking: ProviderModelParams,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ModelPricing {
    input: Option<f64>,
    output: Option<f64>,
    cache_read: Option<f64>,
    cache_write: Option<f64>,
    reasoning: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProviderModelParams {
    temperature: Option<f32>,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    disable_thinking: Option<bool>,
}

#[derive(Debug, Clone)]
struct ResolvedModelParams {
    temperature: f32,
    top_p: Option<f32>,
    max_tokens: Option<u32>,
    disable_thinking: bool,
}

#[derive(Debug, Clone)]
struct ResolvedModelCapabilities {
    context_length: u32,
    max_completion_tokens: Option<u32>,
    reserved_output_tokens: u32,
    reserved_compression_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OpenRouterCatalogModel {
    id: String,
    name: Option<String>,
    context_length: Option<u32>,
    max_completion_tokens: Option<u32>,
    pricing: ModelPricing,
    fetched_at: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct OpenRouterCatalogRefreshResult {
    fetched_at: String,
    model_count: usize,
    matched_count: usize,
    conflict_count: usize,
    providers: Vec<ProviderConfig>,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct UsageEvent {
    id: String,
    run_id: String,
    conversation_id: String,
    message_id: Option<String>,
    provider_id: String,
    model_id: String,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    cache_read_tokens: Option<u64>,
    cache_write_tokens: Option<u64>,
    #[serde(skip_serializing)]
    cost_usd: Option<f64>,
    missing_usage: bool,
    created_at: String,
}

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConversationUsageSummary {
    conversation_id: String,
    event_count: u64,
    missing_usage_count: u64,
    input_tokens: u64,
    output_tokens: u64,
    total_tokens: u64,
    reasoning_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    latest_input_tokens: Option<u64>,
    latest_total_tokens: Option<u64>,
    latest_created_at: Option<String>,
}

fn default_true() -> bool {
    true
}

fn default_model_mode() -> String {
    "normal".into()
}

fn default_reserved_output_tokens() -> u32 {
    4096
}

fn default_reserved_compression_tokens() -> u32 {
    2048
}

fn default_pricing_source() -> String {
    "manual".into()
}

fn default_model_config_from_enabled(enabled: bool) -> ProviderModelConfig {
    ProviderModelConfig {
        enabled,
        default_mode: "normal".into(),
        normal_enabled: true,
        thinking_enabled: false,
        context_length: None,
        max_completion_tokens: None,
        reserved_output_tokens: default_reserved_output_tokens(),
        reserved_compression_tokens: default_reserved_compression_tokens(),
        pricing: ModelPricing::default(),
        pricing_source: default_pricing_source(),
        catalog_matched_model_id: None,
        catalog_match_status: None,
        normal: ProviderModelParams::default(),
        thinking: ProviderModelParams {
            disable_thinking: Some(false),
            ..ProviderModelParams::default()
        },
    }
}

fn normalize_provider_config(mut provider: ProviderConfig) -> ProviderConfig {
    if provider.model_ids.is_empty() && !provider.default_model.trim().is_empty() {
        provider.model_ids = vec![provider.default_model.clone()];
    }
    if provider.default_model.trim().is_empty() {
        provider.default_model = provider.model_ids.first().cloned().unwrap_or_default();
    }
    let model_ids = provider.model_ids.clone();
    provider.model_states = model_ids
        .iter()
        .map(|model_id| {
            let enabled = provider
                .model_configs
                .get(model_id)
                .map(|config| config.enabled)
                .or_else(|| provider.model_states.get(model_id).copied())
                .unwrap_or(true);
            (model_id.clone(), enabled)
        })
        .collect();
    provider.model_configs = model_ids
        .iter()
        .map(|model_id| {
            let mut config = provider
                .model_configs
                .get(model_id)
                .cloned()
                .unwrap_or_else(|| {
                    default_model_config_from_enabled(
                        provider.model_states.get(model_id).copied().unwrap_or(true),
                    )
                });
            if config.default_mode != "thinking" {
                config.default_mode = "normal".into();
            }
            if !config.normal_enabled && config.thinking_enabled {
                config.default_mode = "thinking".into();
            } else if !config.thinking_enabled && config.default_mode == "thinking" {
                config.default_mode = "normal".into();
            }
            if config.reserved_output_tokens == 0 {
                config.reserved_output_tokens = default_reserved_output_tokens();
            }
            if config.reserved_compression_tokens == 0 {
                config.reserved_compression_tokens = default_reserved_compression_tokens();
            }
            (model_id.clone(), config)
        })
        .collect();
    provider
}

fn model_config_for_provider_model(
    provider: &ProviderConfig,
    model_id: &str,
) -> ProviderModelConfig {
    provider
        .model_configs
        .get(model_id)
        .cloned()
        .unwrap_or_else(|| {
            default_model_config_from_enabled(
                provider.model_states.get(model_id).copied().unwrap_or(true),
            )
        })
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
    #[serde(default)]
    turn_boundary: bool,
    #[serde(default)]
    tool_intro: bool,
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
    message_id: Option<String>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AgentDefinition {
    id: String,
    slug: String,
    name: String,
    description: Option<String>,
    prompt: String,
    tool_access: String,
    built_in: bool,
    enabled: bool,
    created_at: String,
    updated_at: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChatStartPayload {
    conversation_id: String,
    content: String,
    agent_id: Option<String>,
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

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ConversationSnapshot {
    conversation: Conversation,
    messages: Vec<Message>,
    runs: Vec<ChatRun>,
    tool_calls: Vec<ToolCall>,
    task_list: Option<TaskList>,
    subagent_runs: Vec<SubagentRun>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TraceNode {
    id: String,
    trace_id: String,
    parent_id: Option<String>,
    conversation_id: String,
    run_id: Option<String>,
    message_id: Option<String>,
    related_id: Option<String>,
    node_type: String,
    label: String,
    status: String,
    input_json: Option<Value>,
    output_json: Option<Value>,
    error: Option<String>,
    metadata_json: Option<Value>,
    started_at: String,
    finished_at: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceSearchRun {
    conversation: Conversation,
    nodes: Vec<TraceNode>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct TraceSearchResult {
    items: Vec<TraceSearchRun>,
    total: i64,
    limit: i64,
    offset: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentCollection {
    id: String,
    name: String,
    description: Option<String>,
    created_at: String,
    updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LibraryDocument {
    id: String,
    collection_id: String,
    title: String,
    content: String,
    summary: Option<String>,
    source_type: String,
    source_path: Option<String>,
    created_at: String,
    updated_at: String,
    deleted_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentActivity {
    id: String,
    run_id: Option<String>,
    conversation_id: Option<String>,
    message_id: Option<String>,
    source: String,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    action: String,
    status: String,
    collection_id: Option<String>,
    collection_name: Option<String>,
    document_id: Option<String>,
    document_title: Option<String>,
    document_created_at: Option<String>,
    detail: Option<String>,
    error: Option<String>,
    created_at: String,
    updated_at: String,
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
    subagent_run: Option<SubagentRun>,
    document_activity: Option<DocumentActivity>,
    approval: Option<McpToolApprovalEvent>,
    option_confirmation: Option<OptionConfirmationEvent>,
    trace_node: Option<TraceNode>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct McpToolApprovalPayload {
    approval_id: String,
    approved: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
struct OptionConfirmationChoice {
    id: String,
    label: String,
    description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct OptionConfirmationEvent {
    confirmation_id: String,
    run_id: String,
    conversation_id: String,
    message_id: String,
    source: String,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    question: String,
    options: Vec<OptionConfirmationChoice>,
    allow_custom: bool,
    created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    selected_option_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    custom_value: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cancelled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resolved_at: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OptionConfirmationRespondPayload {
    confirmation_id: String,
    selected_option_id: Option<String>,
    custom_value: Option<String>,
    cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct OptionConfirmationResponse {
    selected_option_id: Option<String>,
    label: Option<String>,
    custom_value: Option<String>,
    cancelled: bool,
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
    agent_tool_access: String,
    option_confirmation_enabled: bool,
    orchestration_intent: OrchestrationIntent,
    recovering_from_max_turns: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptMode {
    Main,
    Quick,
    Subagent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrchestrationIntent {
    Simple,
    Complex,
    Quick,
}

const DEFAULT_AGENT_MAX_TURNS: usize = 20;
const COMPLEX_AGENT_MAX_TURNS: usize = 40;
const SUBAGENT_MAX_TURNS: usize = 30;
const TITLE_GENERATION_MAX_TOKENS: u32 = 32;
const DOCUMENT_READ_DEFAULT_MAX_CHARS: usize = 2400;
const APPROVAL_WAIT_TIMEOUT_SECS: u64 = 120;
const AUTO_CONTINUE_TOKEN_MARGIN: u64 = 128;
const AUTO_CONTINUE_MAX_CYCLES: u8 = 3;
const TOOL_RESULT_PERSIST_MAX_CHARS: usize = 24_000;
const SUBAGENT_RESULT_PERSIST_MAX_CHARS: usize = 24_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SystemConfig {
    system_provider_id: Option<String>,
    system_model_id: Option<String>,
    #[serde(default)]
    runtime_params: HashMap<String, SystemRuntimeParamValue>,
}

impl Default for SystemConfig {
    fn default() -> Self {
        default_system_config()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum SystemRuntimeParamValue {
    Number(f64),
    Boolean(bool),
    String(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SystemConfigPayload {
    system_provider_id: Option<String>,
    system_model_id: Option<String>,
    #[serde(default)]
    runtime_params: HashMap<String, SystemRuntimeParamValue>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct SystemRuntimeParamMeta {
    key: &'static str,
    label: &'static str,
    description: &'static str,
    value_type: &'static str,
    default_value: SystemRuntimeParamValue,
    min: Option<f64>,
    max: Option<f64>,
    options: Option<Vec<&'static str>>,
    category: &'static str,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AiAssistGeneratePayload {
    kind: String,
    title: Option<String>,
    description: Option<String>,
    prompt: Option<String>,
    input: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct AiAssistGenerateResult {
    text: String,
}

fn runtime_param_meta() -> Vec<SystemRuntimeParamMeta> {
    vec![
        SystemRuntimeParamMeta {
            key: "agent.maxTurns.normal",
            label: "主 Agent 普通最大工具轮次",
            description: "普通任务在一次模型运行中允许的最大工具轮次。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(DEFAULT_AGENT_MAX_TURNS as f64),
            min: Some(1.0),
            max: Some(200.0),
            options: None,
            category: "Agent",
        },
        SystemRuntimeParamMeta {
            key: "agent.maxTurns.complex",
            label: "主 Agent 复杂最大工具轮次",
            description: "复杂任务在一次模型运行中允许的最大工具轮次。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(COMPLEX_AGENT_MAX_TURNS as f64),
            min: Some(1.0),
            max: Some(300.0),
            options: None,
            category: "Agent",
        },
        SystemRuntimeParamMeta {
            key: "subagent.maxTurns",
            label: "子 Agent 最大工具轮次",
            description: "每个 runtime subagent 允许的最大工具轮次。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(SUBAGENT_MAX_TURNS as f64),
            min: Some(1.0),
            max: Some(200.0),
            options: None,
            category: "Agent",
        },
        SystemRuntimeParamMeta {
            key: "title.maxTokens",
            label: "标题生成 maxTokens",
            description: "会话标题自动生成的最大输出 token 数。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(TITLE_GENERATION_MAX_TOKENS as f64),
            min: Some(8.0),
            max: Some(256.0),
            options: None,
            category: "生成",
        },
        SystemRuntimeParamMeta {
            key: "document.read.maxChars",
            label: "文档读取默认 maxChars",
            description: "read_document 未指定 maxChars 时读取的默认字符数。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(DOCUMENT_READ_DEFAULT_MAX_CHARS as f64),
            min: Some(200.0),
            max: Some(12000.0),
            options: None,
            category: "文档",
        },
        SystemRuntimeParamMeta {
            key: "approval.timeoutSecs",
            label: "approval 等待超时秒数",
            description: "MCP 工具审批等待用户响应的最长时间。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(APPROVAL_WAIT_TIMEOUT_SECS as f64),
            min: Some(10.0),
            max: Some(3600.0),
            options: None,
            category: "确认",
        },
        SystemRuntimeParamMeta {
            key: "generation.autoContinueTokenMargin",
            label: "自动续写 token margin",
            description: "输出接近 maxTokens 时触发自动续写的 token 余量。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(AUTO_CONTINUE_TOKEN_MARGIN as f64),
            min: Some(1.0),
            max: Some(2048.0),
            options: None,
            category: "生成",
        },
        SystemRuntimeParamMeta {
            key: "generation.autoContinueMaxCycles",
            label: "自动续写最大轮次",
            description: "单次回复因输出上限或结构未完成而自动续写的最大次数。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(AUTO_CONTINUE_MAX_CYCLES as f64),
            min: Some(0.0),
            max: Some(20.0),
            options: None,
            category: "生成",
        },
        SystemRuntimeParamMeta {
            key: "persistence.toolResultMaxChars",
            label: "工具结果持久化长度",
            description: "保存工具结果摘要时保留的最大字符数。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(TOOL_RESULT_PERSIST_MAX_CHARS as f64),
            min: Some(1000.0),
            max: Some(100000.0),
            options: None,
            category: "持久化",
        },
        SystemRuntimeParamMeta {
            key: "persistence.subagentResultMaxChars",
            label: "子 Agent 结果持久化长度",
            description: "保存子 Agent 结果时保留的最大字符数。",
            value_type: "number",
            default_value: SystemRuntimeParamValue::Number(
                SUBAGENT_RESULT_PERSIST_MAX_CHARS as f64,
            ),
            min: Some(1000.0),
            max: Some(100000.0),
            options: None,
            category: "持久化",
        },
    ]
}

fn default_system_config() -> SystemConfig {
    SystemConfig {
        system_provider_id: None,
        system_model_id: None,
        runtime_params: runtime_param_meta()
            .into_iter()
            .map(|meta| (meta.key.to_string(), meta.default_value))
            .collect(),
    }
}

fn normalize_system_config(payload: SystemConfigPayload) -> Result<SystemConfig, String> {
    let mut config = default_system_config();
    config.system_provider_id = payload
        .system_provider_id
        .and_then(|value| (!value.trim().is_empty()).then(|| value.trim().to_string()));
    config.system_model_id = payload
        .system_model_id
        .and_then(|value| (!value.trim().is_empty()).then(|| value.trim().to_string()));
    for meta in runtime_param_meta() {
        let Some(value) = payload.runtime_params.get(meta.key).cloned() else {
            continue;
        };
        let normalized = match (meta.value_type, value) {
            ("number", SystemRuntimeParamValue::Number(value)) => {
                if let Some(min) = meta.min {
                    if value < min {
                        return Err(format!("{} must be at least {}.", meta.label, min));
                    }
                }
                if let Some(max) = meta.max {
                    if value > max {
                        return Err(format!("{} must be at most {}.", meta.label, max));
                    }
                }
                SystemRuntimeParamValue::Number(value)
            }
            ("boolean", SystemRuntimeParamValue::Boolean(value)) => {
                SystemRuntimeParamValue::Boolean(value)
            }
            ("string" | "enum", SystemRuntimeParamValue::String(value)) => {
                if let Some(options) = &meta.options {
                    if !options.iter().any(|option| *option == value) {
                        return Err(format!("{} has an unsupported value.", meta.label));
                    }
                }
                SystemRuntimeParamValue::String(value)
            }
            _ => return Err(format!("{} has the wrong value type.", meta.label)),
        };
        config
            .runtime_params
            .insert(meta.key.to_string(), normalized);
    }
    Ok(config)
}

fn system_number(config: &SystemConfig, key: &str, fallback: f64) -> f64 {
    match config.runtime_params.get(key) {
        Some(SystemRuntimeParamValue::Number(value)) => *value,
        _ => fallback,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BuiltinToolPolicy {
    TaskList,
    Subagents,
    Confirmation,
    DocumentLibrary,
}

#[derive(Clone)]
struct PromptContext {
    mode: PromptMode,
    tool_access: String,
    enabled_builtin_tools: HashSet<BuiltinToolPolicy>,
    enabled_mcp_tools: bool,
    option_confirmation_enabled: bool,
    document_write_enabled: bool,
    orchestration_intent: OrchestrationIntent,
    recovering_from_max_turns: bool,
}

struct PromptModule {
    id: &'static str,
    priority: u16,
    content: &'static str,
}

#[derive(Clone, Default)]
struct RigHookState {
    current_assistant_message_id: String,
    current_assistant_has_text: bool,
    current_turn_closed_for_tools: bool,
    needs_followup_message: bool,
    auto_continue_tail_anchor: Option<String>,
    model_call_sequence: u32,
    current_model_trace_node_id: Option<String>,
    current_model_started_at: Option<String>,
    tool_calls_by_internal_id: HashMap<String, ToolCall>,
}

#[derive(Clone)]
struct RigRunHook {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
    hook_state: Arc<Mutex<RigHookState>>,
    tools: Vec<McpRuntimeTool>,
    context_input_budget: u32,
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

#[derive(Clone)]
struct SubagentRigTool {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
    provider: ProviderConfig,
    api_key: String,
    system_prompt: Option<String>,
    temperature: f32,
    max_tokens: Option<u32>,
    disable_thinking: bool,
    option_confirmation_enabled: bool,
}

#[derive(Clone)]
struct OptionConfirmationRigTool {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
    source: String,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    message_id: String,
    hook_state: Option<Arc<Mutex<RigHookState>>>,
}

#[derive(Clone)]
struct DocumentLibraryRigTool {
    app: AppHandle,
    state: AppState,
    ctx: RunContextSnapshot,
    message_id: String,
    hook_state: Option<Arc<Mutex<RigHookState>>>,
    source: String,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    kind: DocumentToolKind,
}

#[derive(Clone)]
enum DocumentToolKind {
    ListCollections,
    SearchDocuments,
    ReadDocumentSummary,
    ReadDocument,
    CreateCollection,
    CreateDocument,
    UpdateDocument,
    PatchDocument,
    DeleteDocument,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SubagentRun {
    id: String,
    batch_id: String,
    parent_run_id: String,
    conversation_id: String,
    message_id: String,
    name: String,
    kind: String,
    role_prompt: String,
    task: String,
    context_summary: Option<String>,
    tool_access: String,
    status: String,
    depends_on: Vec<String>,
    result: Option<String>,
    error: Option<String>,
    created_at: String,
    started_at: Option<String>,
    finished_at: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TaskListToolInput {
    title: Option<String>,
    items: Vec<TaskListToolItemInput>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DelegateSubagentsInput {
    tasks: Vec<DelegateSubagentTaskInput>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DelegateSubagentTaskInput {
    id: Option<String>,
    name: String,
    kind: String,
    role_prompt: String,
    task: String,
    context_summary: Option<String>,
    #[serde(default)]
    depends_on: Vec<String>,
    tool_access: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DelegateSubagentsResult {
    batch_id: String,
    status: String,
    results: Vec<DelegateSubagentResultItem>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct DelegateSubagentResultItem {
    id: String,
    name: String,
    status: String,
    depends_on: Vec<String>,
    result: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConfirmOptionsToolInput {
    question: String,
    options: Vec<OptionConfirmationChoice>,
    allow_custom: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentCollectionPayload {
    id: Option<String>,
    name: String,
    description: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentPayload {
    id: Option<String>,
    collection_id: String,
    title: String,
    content: Option<String>,
    summary: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentPatchPayload {
    document_id: String,
    title: Option<String>,
    summary: Option<String>,
    operations: Vec<DocumentPatchOperation>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentPatchOperation {
    op: String,
    target: Option<String>,
    text: Option<String>,
    replacement: Option<String>,
    occurrence: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentImportPayload {
    collection_id: String,
    path: String,
    title: Option<String>,
    summary: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentSearchInput {
    query: String,
    collection_ids: Option<Vec<String>>,
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentReadInput {
    document_id: String,
    mode: Option<String>,
    max_chars: Option<usize>,
    chunk_ids: Option<Vec<String>>,
    heading: Option<String>,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DocumentDeleteInput {
    document_id: String,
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
    system_config: SystemConfig,
    agents: Vec<AgentDefinition>,
    conversations: Vec<Conversation>,
    messages: HashMap<String, Vec<Message>>,
    runs: HashMap<String, ChatRun>,
    tool_calls: HashMap<String, Vec<ToolCall>>,
    task_lists_by_conversation_id: HashMap<String, TaskList>,
    subagent_runs_by_conversation_id: HashMap<String, Vec<SubagentRun>>,
    document_activities_by_conversation_id: HashMap<String, Vec<DocumentActivity>>,
    trace_nodes_by_conversation_id: HashMap<String, Vec<TraceNode>>,
    usage_events_by_conversation_id: HashMap<String, Vec<UsageEvent>>,
    openrouter_catalog: Vec<OpenRouterCatalogModel>,
    mcp_servers: Vec<McpServerConfig>,
    mcp_profiles: Vec<McpProfile>,
    mcp_clients: HashMap<String, McpClientEntry>,
    mcp_tool_approvals: HashMap<String, oneshot::Sender<bool>>,
    option_confirmations_by_conversation_id: HashMap<String, Vec<OptionConfirmationEvent>>,
    option_confirmation_senders: HashMap<String, oneshot::Sender<OptionConfirmationResponse>>,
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

fn system_config_store_path(app: &AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|error| format!("Failed to resolve app data directory: {error}"))?;
    fs::create_dir_all(&dir)
        .map_err(|error| format!("Failed to create app data directory: {error}"))?;
    Ok(dir.join("system_config.json"))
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

fn visible_run_error(error: &str) -> String {
    if is_max_turn_error(error) {
        format!(
            "已达到本轮最大工具调用轮次，生成已中断。你可以发送“继续”，我会基于当前结果接着处理。\n\n技术细节：{}",
            error
        )
    } else {
        format!(
            "生成过程中遇到错误，已中断本轮响应。\n\n技术细节：{}",
            error
        )
    }
}

fn is_max_turn_error(error: &str) -> bool {
    error.contains("MaxTurnError")
        || error.contains("max turn limit")
        || error.contains("maximum turn")
}

fn visible_subagent_error(error: &str) -> String {
    if error.contains("JsonError") && error.contains("ApiResponse") {
        format!(
            "Subagent failed: 模型服务返回了非 OpenAI-compatible 的响应格式，客户端无法解析。请检查当前 provider 的 base URL、模型名、API key，或服务端是否返回了错误 JSON。\n\n技术细节：{}",
            error
        )
    } else {
        format!("Subagent failed: {error}")
    }
}

fn is_openai_api_response_parse_error(error: &str) -> bool {
    error.contains("JsonError") && error.contains("ApiResponse")
}

fn model_service_error_diagnostics(
    error: &str,
    provider: Option<&ProviderConfig>,
    model_id: Option<&str>,
) -> Value {
    let provider_id = provider.map(|item| item.id.clone());
    let provider_label = provider.map(|item| item.label.clone());
    let provider_type = provider.map(|item| item.provider_type.clone());
    let configured_base_url = provider.and_then(|item| item.base_url.clone());
    let effective_base_url = provider.map(provider_base_url);
    let category = if is_openai_api_response_parse_error(error) {
        "openai_compatible_response_parse_error"
    } else {
        "model_service_error"
    };
    json!({
        "category": category,
        "providerId": provider_id,
        "providerLabel": provider_label,
        "providerType": provider_type,
        "configuredBaseUrl": configured_base_url,
        "effectiveBaseUrl": effective_base_url,
        "modelId": model_id,
        "rawClientError": error,
        "notes": [
            "The client expected an OpenAI-compatible chat completion response.",
            "If category is openai_compatible_response_parse_error, the server likely returned an error JSON, HTML, or another non-chat-completion shape.",
            "Check provider base URL, model id, API key, account balance, and rate limits."
        ],
    })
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
    let conn =
        Connection::open(path).map_err(|error| format!("Failed to open database: {error}"))?;
    conn.execute_batch("PRAGMA foreign_keys = ON;")
        .map_err(|error| format!("Failed to enable database foreign keys: {error}"))?;
    Ok(conn)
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
            turn_boundary INTEGER NOT NULL DEFAULT 0,
            tool_intro INTEGER NOT NULL DEFAULT 0,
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

        CREATE TABLE IF NOT EXISTS subagent_runs (
            id TEXT PRIMARY KEY,
            batch_id TEXT NOT NULL,
            parent_run_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            name TEXT NOT NULL,
            kind TEXT,
            role_prompt TEXT NOT NULL,
            task TEXT NOT NULL,
            context_summary TEXT,
            tool_access TEXT NOT NULL,
            status TEXT NOT NULL,
            depends_on TEXT NOT NULL,
            result TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_subagent_runs_conversation
            ON subagent_runs(conversation_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_subagent_runs_parent_run
            ON subagent_runs(parent_run_id, created_at);

        CREATE TABLE IF NOT EXISTS task_lists (
            id TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL UNIQUE,
            message_id TEXT,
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

        CREATE TABLE IF NOT EXISTS agents (
            id TEXT PRIMARY KEY,
            slug TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL,
            description TEXT,
            prompt TEXT NOT NULL,
            tool_access TEXT NOT NULL,
            built_in INTEGER NOT NULL,
            enabled INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS document_collections (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            collection_id TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            summary TEXT,
            source_type TEXT NOT NULL,
            source_path TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            deleted_at TEXT,
            FOREIGN KEY(collection_id) REFERENCES document_collections(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_documents_collection
            ON documents(collection_id, created_at);

        CREATE TABLE IF NOT EXISTS document_chunks (
            id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            collection_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            heading TEXT,
            content TEXT NOT NULL,
            token_estimate INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_document_chunks_document
            ON document_chunks(document_id, position);

        CREATE VIRTUAL TABLE IF NOT EXISTS document_chunks_fts USING fts5(
            chunk_id UNINDEXED,
            document_id UNINDEXED,
            collection_id UNINDEXED,
            title,
            heading,
            content
        );

        CREATE TABLE IF NOT EXISTS document_activities (
            id TEXT PRIMARY KEY,
            run_id TEXT,
            conversation_id TEXT,
            message_id TEXT,
            source TEXT NOT NULL DEFAULT 'main',
            subagent_run_id TEXT,
            subagent_name TEXT,
            action TEXT NOT NULL,
            status TEXT NOT NULL,
            collection_id TEXT,
            collection_name TEXT,
            document_id TEXT,
            document_title TEXT,
            document_created_at TEXT,
            detail TEXT,
            error TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_document_activities_conversation
            ON document_activities(conversation_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_document_activities_run
            ON document_activities(run_id, created_at);

        CREATE TABLE IF NOT EXISTS option_confirmations (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'main',
            subagent_run_id TEXT,
            subagent_name TEXT,
            question TEXT NOT NULL,
            options_json TEXT NOT NULL,
            allow_custom INTEGER NOT NULL,
            selected_option_id TEXT,
            label TEXT,
            custom_value TEXT,
            cancelled INTEGER,
            created_at TEXT NOT NULL,
            resolved_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_option_confirmations_conversation
            ON option_confirmations(conversation_id, created_at);

        CREATE TABLE IF NOT EXISTS trace_nodes (
            id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            parent_id TEXT,
            conversation_id TEXT NOT NULL,
            run_id TEXT,
            message_id TEXT,
            related_id TEXT,
            node_type TEXT NOT NULL,
            label TEXT NOT NULL,
            status TEXT NOT NULL,
            input_json TEXT,
            output_json TEXT,
            error TEXT,
            metadata_json TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            FOREIGN KEY(parent_id) REFERENCES trace_nodes(id) ON DELETE CASCADE,
            FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
            FOREIGN KEY(run_id) REFERENCES runs(id) ON DELETE CASCADE,
            FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_trace_nodes_conversation
            ON trace_nodes(conversation_id, started_at);
        CREATE INDEX IF NOT EXISTS idx_trace_nodes_run
            ON trace_nodes(run_id, started_at);
        CREATE INDEX IF NOT EXISTS idx_trace_nodes_message
            ON trace_nodes(message_id, started_at);

        CREATE TABLE IF NOT EXISTS usage_events (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            conversation_id TEXT NOT NULL,
            message_id TEXT,
            provider_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            total_tokens INTEGER,
            reasoning_tokens INTEGER,
            cache_read_tokens INTEGER,
            cache_write_tokens INTEGER,
            cost_usd REAL,
            missing_usage INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_usage_events_conversation
            ON usage_events(conversation_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_usage_events_run
            ON usage_events(run_id, created_at);

        CREATE TABLE IF NOT EXISTS openrouter_model_catalog (
            id TEXT PRIMARY KEY,
            name TEXT,
            context_length INTEGER,
            max_completion_tokens INTEGER,
            pricing_json TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        );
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
    match conn.execute("ALTER TABLE task_lists ADD COLUMN message_id TEXT", []) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate task lists table: {error}")),
    }
    match conn.execute("ALTER TABLE subagent_runs ADD COLUMN kind TEXT", []) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate subagent runs table: {error}")),
    }
    match conn.execute(
        "ALTER TABLE messages ADD COLUMN turn_boundary INTEGER NOT NULL DEFAULT 0",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate messages table: {error}")),
    }
    match conn.execute(
        "ALTER TABLE messages ADD COLUMN tool_intro INTEGER NOT NULL DEFAULT 0",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate messages table: {error}")),
    }
    match conn.execute(
        "ALTER TABLE document_activities ADD COLUMN source TEXT NOT NULL DEFAULT 'main'",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => {
            return Err(format!(
                "Failed to migrate document activities table: {error}"
            ))
        }
    }
    match conn.execute(
        "ALTER TABLE document_activities ADD COLUMN subagent_run_id TEXT",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => {
            return Err(format!(
                "Failed to migrate document activities table: {error}"
            ))
        }
    }
    match conn.execute(
        "ALTER TABLE document_activities ADD COLUMN subagent_name TEXT",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => {
            return Err(format!(
                "Failed to migrate document activities table: {error}"
            ))
        }
    }
    match conn.execute("ALTER TABLE documents ADD COLUMN deleted_at TEXT", []) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => return Err(format!("Failed to migrate documents table: {error}")),
    }
    match conn.execute(
        "ALTER TABLE document_activities ADD COLUMN document_created_at TEXT",
        [],
    ) {
        Ok(_) => {}
        Err(error) if error.to_string().contains("duplicate column name") => {}
        Err(error) => {
            return Err(format!(
                "Failed to migrate document activities table: {error}"
            ))
        }
    }
    Ok(())
}

fn builtin_agents() -> Vec<AgentDefinition> {
    Vec::new()
}

fn removed_builtin_agent_ids() -> &'static [&'static str] {
    &["agent_planner", "agent_worker", "agent_reviewer"]
}

fn removed_builtin_agent_slugs() -> &'static [&'static str] {
    &["planner", "worker", "reviewer"]
}

fn normalize_tool_access(value: &str) -> &'static str {
    match value {
        "none" => "none",
        "readOnly" | "readonly" | "read_only" => "readOnly",
        "all" => "all",
        _ => "none",
    }
}

fn tool_access_rank(value: &str) -> u8 {
    match normalize_tool_access(value) {
        "all" => 2,
        "readOnly" => 1,
        _ => 0,
    }
}

fn clamp_tool_access(requested: Option<&str>, maximum: &str) -> String {
    let requested = normalize_tool_access(requested.unwrap_or(maximum));
    let maximum = normalize_tool_access(maximum);
    if tool_access_rank(requested) > tool_access_rank(maximum) {
        maximum.into()
    } else {
        requested.into()
    }
}

fn row_to_agent(row: &rusqlite::Row<'_>) -> rusqlite::Result<AgentDefinition> {
    Ok(AgentDefinition {
        id: row.get("id")?,
        slug: row.get("slug")?,
        name: row.get("name")?,
        description: row.get("description")?,
        prompt: row.get("prompt")?,
        tool_access: row.get("tool_access")?,
        built_in: row.get::<_, i64>("built_in")? != 0,
        enabled: row.get::<_, i64>("enabled")? != 0,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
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
        turn_boundary: row.get::<_, i64>("turn_boundary").unwrap_or(0) != 0,
        tool_intro: row.get::<_, i64>("tool_intro").unwrap_or(0) != 0,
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

fn row_to_subagent_run(row: &rusqlite::Row<'_>) -> rusqlite::Result<SubagentRun> {
    let depends_on: String = row.get("depends_on")?;
    Ok(SubagentRun {
        id: row.get("id")?,
        batch_id: row.get("batch_id")?,
        parent_run_id: row.get("parent_run_id")?,
        conversation_id: row.get("conversation_id")?,
        message_id: row.get("message_id")?,
        name: row.get("name")?,
        kind: row
            .get::<_, Option<String>>("kind")?
            .unwrap_or_else(|| "agent".into()),
        role_prompt: row.get("role_prompt")?,
        task: row.get("task")?,
        context_summary: row.get("context_summary")?,
        tool_access: row.get("tool_access")?,
        status: row.get("status")?,
        depends_on: serde_json::from_str(&depends_on).unwrap_or_default(),
        result: row.get("result")?,
        error: row.get("error")?,
        created_at: row.get("created_at")?,
        started_at: row.get("started_at")?,
        finished_at: row.get("finished_at")?,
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
) -> rusqlite::Result<(
    String,
    String,
    Option<String>,
    Option<String>,
    String,
    String,
    String,
    String,
)> {
    Ok((
        row.get("id")?,
        row.get("conversation_id")?,
        row.get("message_id")?,
        row.get("title")?,
        row.get("status")?,
        row.get("last_run_id")?,
        row.get("created_at")?,
        row.get("updated_at")?,
    ))
}

fn row_to_document_collection(row: &rusqlite::Row<'_>) -> rusqlite::Result<DocumentCollection> {
    Ok(DocumentCollection {
        id: row.get("id")?,
        name: row.get("name")?,
        description: row.get("description")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_library_document(row: &rusqlite::Row<'_>) -> rusqlite::Result<LibraryDocument> {
    Ok(LibraryDocument {
        id: row.get("id")?,
        collection_id: row.get("collection_id")?,
        title: row.get("title")?,
        content: row.get("content")?,
        summary: row.get("summary")?,
        source_type: row.get("source_type")?,
        source_path: row.get("source_path")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        deleted_at: row.get("deleted_at")?,
    })
}

fn row_to_document_activity(row: &rusqlite::Row<'_>) -> rusqlite::Result<DocumentActivity> {
    Ok(DocumentActivity {
        id: row.get("id")?,
        run_id: row.get("run_id")?,
        conversation_id: row.get("conversation_id")?,
        message_id: row.get("message_id")?,
        source: row.get("source")?,
        subagent_run_id: row.get("subagent_run_id")?,
        subagent_name: row.get("subagent_name")?,
        action: row.get("action")?,
        status: row.get("status")?,
        collection_id: row.get("collection_id")?,
        collection_name: row.get("collection_name")?,
        document_id: row.get("document_id")?,
        document_title: row.get("document_title")?,
        document_created_at: row.get("document_created_at")?,
        detail: row.get("detail")?,
        error: row.get("error")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
    })
}

fn row_to_option_confirmation(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<OptionConfirmationEvent> {
    let options_json: String = row.get("options_json")?;
    let options = serde_json::from_str(&options_json).unwrap_or_default();
    let cancelled: Option<i64> = row.get("cancelled")?;
    Ok(OptionConfirmationEvent {
        confirmation_id: row.get("id")?,
        run_id: row.get("run_id")?,
        conversation_id: row.get("conversation_id")?,
        message_id: row.get("message_id")?,
        source: row.get("source")?,
        subagent_run_id: row.get("subagent_run_id")?,
        subagent_name: row.get("subagent_name")?,
        question: row.get("question")?,
        options,
        allow_custom: row.get::<_, i64>("allow_custom")? != 0,
        created_at: row.get("created_at")?,
        selected_option_id: row.get("selected_option_id")?,
        label: row.get("label")?,
        custom_value: row.get("custom_value")?,
        cancelled: cancelled.map(|value| value != 0),
        resolved_at: row.get("resolved_at")?,
    })
}

fn parse_optional_json(value: Option<String>) -> Option<Value> {
    value.and_then(|text| serde_json::from_str(&text).ok())
}

fn row_to_trace_node(row: &rusqlite::Row<'_>) -> rusqlite::Result<TraceNode> {
    Ok(TraceNode {
        id: row.get("id")?,
        trace_id: row.get("trace_id")?,
        parent_id: row.get("parent_id")?,
        conversation_id: row.get("conversation_id")?,
        run_id: row.get("run_id")?,
        message_id: row.get("message_id")?,
        related_id: row.get("related_id")?,
        node_type: row.get("node_type")?,
        label: row.get("label")?,
        status: row.get("status")?,
        input_json: parse_optional_json(row.get("input_json")?),
        output_json: parse_optional_json(row.get("output_json")?),
        error: row.get("error")?,
        metadata_json: parse_optional_json(row.get("metadata_json")?),
        started_at: row.get("started_at")?,
        finished_at: row.get("finished_at")?,
    })
}

fn row_to_usage_event(row: &rusqlite::Row<'_>) -> rusqlite::Result<UsageEvent> {
    let to_u64 = |value: Option<i64>| value.and_then(|item| u64::try_from(item).ok());
    Ok(UsageEvent {
        id: row.get("id")?,
        run_id: row.get("run_id")?,
        conversation_id: row.get("conversation_id")?,
        message_id: row.get("message_id")?,
        provider_id: row.get("provider_id")?,
        model_id: row.get("model_id")?,
        input_tokens: to_u64(row.get("input_tokens")?),
        output_tokens: to_u64(row.get("output_tokens")?),
        total_tokens: to_u64(row.get("total_tokens")?),
        reasoning_tokens: to_u64(row.get("reasoning_tokens")?),
        cache_read_tokens: to_u64(row.get("cache_read_tokens")?),
        cache_write_tokens: to_u64(row.get("cache_write_tokens")?),
        cost_usd: row.get("cost_usd")?,
        missing_usage: row.get::<_, i64>("missing_usage")? != 0,
        created_at: row.get("created_at")?,
    })
}

fn row_to_catalog_model(row: &rusqlite::Row<'_>) -> rusqlite::Result<OpenRouterCatalogModel> {
    let pricing_json: String = row.get("pricing_json")?;
    Ok(OpenRouterCatalogModel {
        id: row.get("id")?,
        name: row.get("name")?,
        context_length: row
            .get::<_, Option<i64>>("context_length")?
            .and_then(|value| u32::try_from(value).ok()),
        max_completion_tokens: row
            .get::<_, Option<i64>>("max_completion_tokens")?
            .and_then(|value| u32::try_from(value).ok()),
        pricing: serde_json::from_str(&pricing_json).unwrap_or_default(),
        fetched_at: row.get("fetched_at")?,
    })
}

fn insert_conversation_db(path: &PathBuf, conversation: &Conversation) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT INTO conversations
        (id, title, created_at, updated_at, system_prompt, provider_id, model_id, temperature, top_p, max_tokens, mcp_profile_id, quick_panel_mcp_enabled)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            updated_at = excluded.updated_at,
            system_prompt = excluded.system_prompt,
            provider_id = excluded.provider_id,
            model_id = excluded.model_id,
            temperature = excluded.temperature,
            top_p = excluded.top_p,
            max_tokens = excluded.max_tokens,
            mcp_profile_id = excluded.mcp_profile_id,
            quick_panel_mcp_enabled = excluded.quick_panel_mcp_enabled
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
        INSERT INTO messages
        (id, conversation_id, run_id, sequence, role, content, status, provider_id, model_id, token_usage, error, turn_boundary, tool_intro, created_at, updated_at)
        VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13,
            COALESCE((SELECT created_at FROM messages WHERE id = ?1), ?14),
            ?14
        )
        ON CONFLICT(id) DO UPDATE SET
            conversation_id = excluded.conversation_id,
            run_id = excluded.run_id,
            sequence = excluded.sequence,
            role = excluded.role,
            content = excluded.content,
            status = excluded.status,
            provider_id = excluded.provider_id,
            model_id = excluded.model_id,
            token_usage = excluded.token_usage,
            error = excluded.error,
            turn_boundary = excluded.turn_boundary,
            tool_intro = excluded.tool_intro,
            updated_at = excluded.updated_at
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
            if message.turn_boundary { 1_i64 } else { 0_i64 },
            if message.tool_intro { 1_i64 } else { 0_i64 },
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
        INSERT INTO runs
        (id, conversation_id, status, current_assistant_message_id, created_at, updated_at, cancelled_at, error)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
        ON CONFLICT(id) DO UPDATE SET
            conversation_id = excluded.conversation_id,
            status = excluded.status,
            current_assistant_message_id = excluded.current_assistant_message_id,
            updated_at = excluded.updated_at,
            cancelled_at = excluded.cancelled_at,
            error = excluded.error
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
        (id, conversation_id, message_id, title, status, last_run_id, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
        "#,
        params![
            task_list.id,
            task_list.conversation_id,
            task_list.message_id,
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

fn insert_agent_db(path: &PathBuf, agent: &AgentDefinition) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO agents
        (id, slug, name, description, prompt, tool_access, built_in, enabled, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
        "#,
        params![
            agent.id,
            agent.slug,
            agent.name,
            agent.description,
            agent.prompt,
            normalize_tool_access(&agent.tool_access),
            i64::from(agent.built_in),
            i64::from(agent.enabled),
            agent.created_at,
            agent.updated_at,
        ],
    )
    .map_err(|error| format!("Failed to save agent: {error}"))?;
    Ok(())
}

fn load_agents_db(path: &PathBuf) -> Result<Vec<AgentDefinition>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM agents ORDER BY built_in DESC, name ASC")
        .map_err(|error| format!("Failed to prepare agent query: {error}"))?;
    let rows = stmt
        .query_map([], row_to_agent)
        .map_err(|error| format!("Failed to query agents: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read agents: {error}"))
}

fn seed_builtin_agents_db(path: &PathBuf) -> Result<(), String> {
    prune_removed_builtin_agents_db(path)?;
    let existing = load_agents_db(path)?;
    for agent in builtin_agents() {
        if existing
            .iter()
            .any(|item| item.id == agent.id || item.slug == agent.slug)
        {
            continue;
        }
        insert_agent_db(path, &agent)?;
    }
    Ok(())
}

fn prune_removed_builtin_agents_db(path: &PathBuf) -> Result<(), String> {
    let conn = open_database(path)?;
    for agent_id in removed_builtin_agent_ids() {
        conn.execute(
            "DELETE FROM agents WHERE id = ?1 AND built_in = 1",
            params![agent_id],
        )
        .map_err(|error| format!("Failed to remove built-in agent: {error}"))?;
    }
    for slug in removed_builtin_agent_slugs() {
        conn.execute(
            "DELETE FROM agents WHERE slug = ?1 AND built_in = 1",
            params![slug],
        )
        .map_err(|error| format!("Failed to remove built-in agent: {error}"))?;
    }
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

fn load_subagent_runs_db(
    path: &PathBuf,
    conversation_id: &str,
) -> Result<Vec<SubagentRun>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM subagent_runs WHERE conversation_id = ?1 ORDER BY created_at ASC")
        .map_err(|error| format!("Failed to prepare subagent run query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_subagent_run)
        .map_err(|error| format!("Failed to query subagent runs: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read subagent runs: {error}"))
}

fn upsert_subagent_run_db(path: &PathBuf, run: &SubagentRun) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT INTO subagent_runs (
            id, batch_id, parent_run_id, conversation_id, message_id, name, kind, role_prompt,
            task, context_summary, tool_access, status, depends_on, result, error,
            created_at, started_at, finished_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
        ON CONFLICT(id) DO UPDATE SET
            batch_id = excluded.batch_id,
            parent_run_id = excluded.parent_run_id,
            conversation_id = excluded.conversation_id,
            message_id = excluded.message_id,
            name = excluded.name,
            kind = excluded.kind,
            role_prompt = excluded.role_prompt,
            task = excluded.task,
            context_summary = excluded.context_summary,
            tool_access = excluded.tool_access,
            status = excluded.status,
            depends_on = excluded.depends_on,
            result = excluded.result,
            error = excluded.error,
            started_at = excluded.started_at,
            finished_at = excluded.finished_at
        "#,
        params![
            run.id,
            run.batch_id,
            run.parent_run_id,
            run.conversation_id,
            run.message_id,
            run.name,
            normalize_subagent_kind(&run.kind),
            run.role_prompt,
            run.task,
            run.context_summary,
            run.tool_access,
            run.status,
            serde_json::to_string(&run.depends_on).unwrap_or_else(|_| "[]".into()),
            run.result,
            run.error,
            run.created_at,
            run.started_at,
            run.finished_at,
        ],
    )
    .map_err(|error| format!("Failed to save subagent run: {error}"))?;
    Ok(())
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
    let Some((id, conversation_id, message_id, title, status, last_run_id, created_at, updated_at)) =
        base
    else {
        return Ok(None);
    };
    let items = load_task_items_db(path, &id)?;
    if items.is_empty() {
        return Ok(None);
    }
    Ok(Some(TaskList {
        id,
        conversation_id,
        message_id,
        title,
        status,
        last_run_id,
        created_at,
        updated_at,
        items,
    }))
}

fn document_summary(content: &str) -> String {
    let summary = content
        .split_whitespace()
        .take(80)
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(420)
        .collect::<String>();
    if summary.trim().is_empty() {
        "空白文档，等待分段写入。".into()
    } else {
        summary
    }
}

fn estimate_tokens(content: &str) -> i64 {
    ((content.chars().count() as f64) / 3.5).ceil().max(1.0) as i64
}

fn split_document_chunks(content: &str) -> Vec<(Option<String>, String)> {
    let mut chunks = Vec::new();
    let mut current_heading: Option<String> = None;
    let mut buffer = String::new();
    for line in content.lines() {
        if line.trim_start().starts_with('#') && !buffer.trim().is_empty() {
            chunks.push((current_heading.clone(), buffer.trim().to_string()));
            buffer.clear();
        }
        if line.trim_start().starts_with('#') {
            current_heading = Some(line.trim().trim_start_matches('#').trim().to_string());
        }
        buffer.push_str(line);
        buffer.push('\n');
        if buffer.chars().count() > 1600 {
            chunks.push((current_heading.clone(), buffer.trim().to_string()));
            buffer.clear();
        }
    }
    if !buffer.trim().is_empty() {
        chunks.push((current_heading, buffer.trim().to_string()));
    }
    if chunks.is_empty() && !content.trim().is_empty() {
        chunks.push((None, content.trim().to_string()));
    }
    chunks
}

fn index_document_chunks_tx(
    tx: &rusqlite::Transaction<'_>,
    document: &LibraryDocument,
) -> Result<(), String> {
    tx.execute(
        "DELETE FROM document_chunks WHERE document_id = ?1",
        params![document.id],
    )
    .map_err(|error| format!("Failed to clear document chunks: {error}"))?;
    tx.execute(
        "DELETE FROM document_chunks_fts WHERE document_id = ?1",
        params![document.id],
    )
    .map_err(|error| format!("Failed to clear document index: {error}"))?;

    let created_at = now();
    for (index, (heading, content)) in split_document_chunks(&document.content)
        .into_iter()
        .enumerate()
    {
        let chunk_id = id("doc_chunk");
        tx.execute(
            r#"
            INSERT INTO document_chunks
            (id, document_id, collection_id, position, heading, content, token_estimate, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            "#,
            params![
                chunk_id,
                document.id,
                document.collection_id,
                index as i64,
                heading,
                content,
                estimate_tokens(&content),
                created_at,
            ],
        )
        .map_err(|error| format!("Failed to save document chunk: {error}"))?;
        tx.execute(
            r#"
            INSERT INTO document_chunks_fts
            (chunk_id, document_id, collection_id, title, heading, content)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            "#,
            params![
                chunk_id,
                document.id,
                document.collection_id,
                document.title,
                heading,
                content,
            ],
        )
        .map_err(|error| format!("Failed to save document index: {error}"))?;
    }
    Ok(())
}

fn save_document_collection_db(
    path: &PathBuf,
    payload: DocumentCollectionPayload,
) -> Result<DocumentCollection, String> {
    let timestamp = now();
    let name = payload.name.trim().to_string();
    if name.is_empty() {
        return Err("Document collection name is required.".into());
    }
    let collection = DocumentCollection {
        id: payload.id.unwrap_or_else(|| id("doc_collection")),
        name,
        description: payload
            .description
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty()),
        created_at: timestamp.clone(),
        updated_at: timestamp,
    };
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT INTO document_collections (id, name, description, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            description = excluded.description,
            updated_at = excluded.updated_at
        "#,
        params![
            collection.id,
            collection.name,
            collection.description,
            collection.created_at,
            collection.updated_at,
        ],
    )
    .map_err(|error| format!("Failed to save document collection: {error}"))?;
    Ok(load_document_collection_db(path, &collection.id)?.unwrap_or(collection))
}

fn load_document_collection_db(
    path: &PathBuf,
    collection_id: &str,
) -> Result<Option<DocumentCollection>, String> {
    let conn = open_database(path)?;
    conn.query_row(
        "SELECT * FROM document_collections WHERE id = ?1",
        params![collection_id],
        row_to_document_collection,
    )
    .optional()
    .map_err(|error| format!("Failed to load document collection: {error}"))
}

fn list_document_collections_db(path: &PathBuf) -> Result<Vec<DocumentCollection>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM document_collections ORDER BY updated_at DESC, name ASC")
        .map_err(|error| format!("Failed to prepare document collection query: {error}"))?;
    let rows = stmt
        .query_map([], row_to_document_collection)
        .map_err(|error| format!("Failed to query document collections: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read document collections: {error}"))
}

fn save_library_document_db(
    path: &PathBuf,
    payload: DocumentPayload,
    source_type: &str,
    source_path: Option<String>,
) -> Result<LibraryDocument, String> {
    let collection = load_document_collection_db(path, &payload.collection_id)?
        .ok_or_else(|| "Document collection not found.".to_string())?;
    let title = payload.title.trim().to_string();
    if title.is_empty() {
        return Err("Document title is required.".into());
    }
    let content = payload.content.unwrap_or_default();
    let timestamp = now();
    let existing = if let Some(document_id) = payload.id.as_deref() {
        load_document_db(path, document_id)?
    } else {
        None
    };
    let document = LibraryDocument {
        id: payload.id.unwrap_or_else(|| id("doc")),
        collection_id: collection.id,
        title,
        content: content.clone(),
        summary: payload
            .summary
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .or_else(|| Some(document_summary(&content))),
        source_type: source_type.into(),
        source_path,
        created_at: existing
            .as_ref()
            .map(|document| document.created_at.clone())
            .unwrap_or_else(|| timestamp.clone()),
        updated_at: timestamp,
        deleted_at: None,
    };
    let mut conn = open_database(path)?;
    let tx = conn
        .transaction()
        .map_err(|error| format!("Failed to start document transaction: {error}"))?;
    tx.execute(
        r#"
        INSERT INTO documents
        (id, collection_id, title, content, summary, source_type, source_path, created_at, updated_at, deleted_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
        ON CONFLICT(id) DO UPDATE SET
            collection_id = excluded.collection_id,
            title = excluded.title,
            content = excluded.content,
            summary = excluded.summary,
            source_type = excluded.source_type,
            source_path = excluded.source_path,
            updated_at = excluded.updated_at,
            deleted_at = NULL
        "#,
        params![
            document.id,
            document.collection_id,
            document.title,
            document.content,
            document.summary,
            document.source_type,
            document.source_path,
            document.created_at,
            document.updated_at,
            document.deleted_at,
        ],
    )
    .map_err(|error| format!("Failed to save document: {error}"))?;
    index_document_chunks_tx(&tx, &document)?;
    tx.commit()
        .map_err(|error| format!("Failed to commit document transaction: {error}"))?;
    Ok(document)
}

fn resolve_patch_anchor(
    content: &str,
    target: &str,
    occurrence: Option<usize>,
) -> Result<(usize, usize), String> {
    if target.is_empty() {
        return Err("Patch target cannot be empty.".into());
    }
    let matches = content.match_indices(target).collect::<Vec<_>>();
    if matches.is_empty() {
        return Err("Patch target was not found in the document.".into());
    }
    let selected = if let Some(occurrence) = occurrence {
        if occurrence == 0 {
            return Err("Patch occurrence is 1-based and must be greater than 0.".into());
        }
        matches.get(occurrence - 1).copied().ok_or_else(|| {
            format!(
                "Patch occurrence {occurrence} was requested, but target appears only {} time(s).",
                matches.len()
            )
        })?
    } else {
        if matches.len() != 1 {
            return Err(format!(
                "Patch target is ambiguous: it appears {} time(s). Provide occurrence to choose one.",
                matches.len()
            ));
        }
        matches[0]
    };
    Ok((selected.0, selected.0 + target.len()))
}

fn apply_document_patch_operations(
    original: &str,
    operations: &[DocumentPatchOperation],
) -> Result<String, String> {
    if operations.is_empty() {
        return Err("Patch operations are required.".into());
    }
    if operations.len() > 50 {
        return Err("Patch operation limit exceeded; use 50 or fewer operations.".into());
    }
    let mut content = original.to_string();
    for (index, operation) in operations.iter().enumerate() {
        let op = operation.op.trim();
        match op {
            "replace" => {
                let target = operation
                    .target
                    .as_deref()
                    .ok_or_else(|| format!("Patch operation {} requires target.", index + 1))?;
                let replacement = operation.replacement.as_deref().ok_or_else(|| {
                    format!("Patch operation {} requires replacement.", index + 1)
                })?;
                let (start, end) = resolve_patch_anchor(&content, target, operation.occurrence)
                    .map_err(|error| format!("Patch operation {} failed: {error}", index + 1))?;
                content.replace_range(start..end, replacement);
            }
            "insertBefore" | "insert_after" | "insertAfter" | "insert_before" => {
                let target = operation
                    .target
                    .as_deref()
                    .ok_or_else(|| format!("Patch operation {} requires target.", index + 1))?;
                let text = operation
                    .text
                    .as_deref()
                    .ok_or_else(|| format!("Patch operation {} requires text.", index + 1))?;
                let (start, end) = resolve_patch_anchor(&content, target, operation.occurrence)
                    .map_err(|error| format!("Patch operation {} failed: {error}", index + 1))?;
                let insert_at = if op == "insertBefore" || op == "insert_before" {
                    start
                } else {
                    end
                };
                content.insert_str(insert_at, text);
            }
            "append" => {
                let text = operation
                    .text
                    .as_deref()
                    .ok_or_else(|| format!("Patch operation {} requires text.", index + 1))?;
                content.push_str(text);
            }
            "prepend" => {
                let text = operation
                    .text
                    .as_deref()
                    .ok_or_else(|| format!("Patch operation {} requires text.", index + 1))?;
                content.insert_str(0, text);
            }
            _ => {
                return Err(format!(
                    "Patch operation {} has unsupported op '{}'.",
                    index + 1,
                    operation.op
                ));
            }
        }
    }
    if content.trim().is_empty() {
        return Err("Patch would leave the document empty.".into());
    }
    Ok(content)
}

fn patch_library_document_db(
    path: &PathBuf,
    payload: DocumentPatchPayload,
) -> Result<(LibraryDocument, usize), String> {
    let existing = load_document_db(path, &payload.document_id)?
        .ok_or_else(|| "Document not found.".to_string())?;
    if existing.deleted_at.is_some() {
        return Err("Document has been deleted.".into());
    }
    let operation_count = payload.operations.len();
    let content = apply_document_patch_operations(&existing.content, &payload.operations)?;
    let title = payload
        .title
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| existing.title.clone());
    let summary = payload
        .summary
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let document = save_library_document_db(
        path,
        DocumentPayload {
            id: Some(existing.id),
            collection_id: existing.collection_id,
            title,
            content: Some(content),
            summary,
        },
        &existing.source_type,
        existing.source_path,
    )?;
    Ok((document, operation_count))
}

fn list_documents_db(path: &PathBuf, collection_id: &str) -> Result<Vec<LibraryDocument>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT * FROM documents WHERE collection_id = ?1 AND deleted_at IS NULL ORDER BY created_at ASC, title ASC",
        )
        .map_err(|error| format!("Failed to prepare document query: {error}"))?;
    let rows = stmt
        .query_map(params![collection_id], row_to_library_document)
        .map_err(|error| format!("Failed to query documents: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read documents: {error}"))
}

fn load_document_db(path: &PathBuf, document_id: &str) -> Result<Option<LibraryDocument>, String> {
    let conn = open_database(path)?;
    conn.query_row(
        "SELECT * FROM documents WHERE id = ?1",
        params![document_id],
        row_to_library_document,
    )
    .optional()
    .map_err(|error| format!("Failed to load document: {error}"))
}

fn delete_document_db(
    path: &PathBuf,
    document_id: &str,
) -> Result<Option<LibraryDocument>, String> {
    let document = load_document_db(path, document_id)?;
    let Some(document) = document else {
        return Ok(None);
    };
    let timestamp = now();
    let conn = open_database(path)?;
    conn.execute(
        "UPDATE documents SET deleted_at = ?2, updated_at = ?2 WHERE id = ?1",
        params![document_id, timestamp],
    )
    .map_err(|error| format!("Failed to delete document: {error}"))?;
    Ok(Some(document))
}

fn save_document_activity_db(path: &PathBuf, activity: &DocumentActivity) -> Result<(), String> {
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO document_activities
        (id, run_id, conversation_id, message_id, source, subagent_run_id, subagent_name,
         action, status, collection_id, collection_name, document_id, document_title,
         document_created_at, detail, error, created_at, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18)
        "#,
        params![
            activity.id,
            activity.run_id,
            activity.conversation_id,
            activity.message_id,
            activity.source,
            activity.subagent_run_id,
            activity.subagent_name,
            activity.action,
            activity.status,
            activity.collection_id,
            activity.collection_name,
            activity.document_id,
            activity.document_title,
            activity.document_created_at,
            activity.detail,
            activity.error,
            activity.created_at,
            activity.updated_at,
        ],
    )
    .map_err(|error| format!("Failed to save document activity: {error}"))?;
    Ok(())
}

fn list_document_activities_db(
    path: &PathBuf,
    conversation_id: &str,
) -> Result<Vec<DocumentActivity>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT * FROM document_activities WHERE conversation_id = ?1 ORDER BY created_at ASC",
        )
        .map_err(|error| format!("Failed to prepare document activity query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_document_activity)
        .map_err(|error| format!("Failed to query document activities: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read document activities: {error}"))
}

fn save_option_confirmation_db(
    path: &PathBuf,
    confirmation: &OptionConfirmationEvent,
) -> Result<(), String> {
    let conn = open_database(path)?;
    let options_json = serde_json::to_string(&confirmation.options)
        .map_err(|error| format!("Failed to encode option confirmation choices: {error}"))?;
    conn.execute(
        r#"
        INSERT OR REPLACE INTO option_confirmations
        (id, run_id, conversation_id, message_id, source, subagent_run_id, subagent_name,
         question, options_json, allow_custom, selected_option_id, label, custom_value,
         cancelled, created_at, resolved_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
        "#,
        params![
            confirmation.confirmation_id,
            confirmation.run_id,
            confirmation.conversation_id,
            confirmation.message_id,
            confirmation.source,
            confirmation.subagent_run_id,
            confirmation.subagent_name,
            confirmation.question,
            options_json,
            if confirmation.allow_custom {
                1_i64
            } else {
                0_i64
            },
            confirmation.selected_option_id,
            confirmation.label,
            confirmation.custom_value,
            confirmation
                .cancelled
                .map(|value| if value { 1_i64 } else { 0_i64 }),
            confirmation.created_at,
            confirmation.resolved_at,
        ],
    )
    .map_err(|error| format!("Failed to save option confirmation: {error}"))?;
    Ok(())
}

const TRACE_STRING_LIMIT: usize = 12_000;

fn truncate_trace_value(value: Value) -> Value {
    match value {
        Value::String(text) => {
            let original_length = text.chars().count();
            if original_length > TRACE_STRING_LIMIT {
                json!({
                    "truncated": true,
                    "originalLength": original_length,
                    "preview": text.chars().take(TRACE_STRING_LIMIT).collect::<String>(),
                })
            } else {
                Value::String(text)
            }
        }
        Value::Array(items) => Value::Array(items.into_iter().map(truncate_trace_value).collect()),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, value)| (key, truncate_trace_value(value)))
                .collect(),
        ),
        other => other,
    }
}

fn encode_trace_json(value: &Option<Value>) -> Result<Option<String>, String> {
    value
        .as_ref()
        .map(|value| {
            serde_json::to_string(&truncate_trace_value(value.clone()))
                .map_err(|error| format!("Failed to encode trace JSON: {error}"))
        })
        .transpose()
}

fn insert_trace_node_db(path: &PathBuf, node: &TraceNode) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT INTO trace_nodes
        (id, trace_id, parent_id, conversation_id, run_id, message_id, related_id, node_type, label,
         status, input_json, output_json, error, metadata_json, started_at, finished_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
        ON CONFLICT(id) DO UPDATE SET
            trace_id = excluded.trace_id,
            parent_id = excluded.parent_id,
            conversation_id = excluded.conversation_id,
            run_id = excluded.run_id,
            message_id = excluded.message_id,
            related_id = excluded.related_id,
            node_type = excluded.node_type,
            label = excluded.label,
            status = excluded.status,
            input_json = excluded.input_json,
            output_json = excluded.output_json,
            error = excluded.error,
            metadata_json = excluded.metadata_json,
            started_at = excluded.started_at,
            finished_at = excluded.finished_at
        "#,
        params![
            node.id,
            node.trace_id,
            node.parent_id,
            node.conversation_id,
            node.run_id,
            node.message_id,
            node.related_id,
            node.node_type,
            node.label,
            node.status,
            encode_trace_json(&node.input_json)?,
            encode_trace_json(&node.output_json)?,
            node.error,
            encode_trace_json(&node.metadata_json)?,
            node.started_at,
            node.finished_at,
        ],
    )
    .map_err(|error| format!("Failed to save trace node: {error}"))?;
    Ok(())
}

fn insert_usage_event_db(path: &PathBuf, event: &UsageEvent) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let conn = open_database(path)?;
    conn.execute(
        r#"
        INSERT INTO usage_events
        (id, run_id, conversation_id, message_id, provider_id, model_id, input_tokens,
         output_tokens, total_tokens, reasoning_tokens, cache_read_tokens, cache_write_tokens,
         cost_usd, missing_usage, created_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
        ON CONFLICT(id) DO UPDATE SET
            run_id = excluded.run_id,
            conversation_id = excluded.conversation_id,
            message_id = excluded.message_id,
            provider_id = excluded.provider_id,
            model_id = excluded.model_id,
            input_tokens = excluded.input_tokens,
            output_tokens = excluded.output_tokens,
            total_tokens = excluded.total_tokens,
            reasoning_tokens = excluded.reasoning_tokens,
            cache_read_tokens = excluded.cache_read_tokens,
            cache_write_tokens = excluded.cache_write_tokens,
            cost_usd = excluded.cost_usd,
            missing_usage = excluded.missing_usage,
            created_at = excluded.created_at
        "#,
        params![
            event.id,
            event.run_id,
            event.conversation_id,
            event.message_id,
            event.provider_id,
            event.model_id,
            event.input_tokens.map(|value| value as i64),
            event.output_tokens.map(|value| value as i64),
            event.total_tokens.map(|value| value as i64),
            event.reasoning_tokens.map(|value| value as i64),
            event.cache_read_tokens.map(|value| value as i64),
            event.cache_write_tokens.map(|value| value as i64),
            event.cost_usd,
            if event.missing_usage { 1_i64 } else { 0_i64 },
            event.created_at,
        ],
    )
    .map_err(|error| format!("Failed to save usage event: {error}"))?;
    Ok(())
}

fn load_usage_events_db(path: &PathBuf, conversation_id: &str) -> Result<Vec<UsageEvent>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM usage_events WHERE conversation_id = ?1 ORDER BY created_at ASC")
        .map_err(|error| format!("Failed to prepare usage query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_usage_event)
        .map_err(|error| format!("Failed to query usage events: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read usage events: {error}"))
}

fn usage_summary_from_events(
    conversation_id: &str,
    events: &[UsageEvent],
) -> ConversationUsageSummary {
    let mut summary = ConversationUsageSummary {
        conversation_id: conversation_id.to_string(),
        event_count: events.len() as u64,
        ..ConversationUsageSummary::default()
    };
    for event in events {
        if event.missing_usage {
            summary.missing_usage_count += 1;
        }
        summary.input_tokens += event.input_tokens.unwrap_or(0);
        summary.output_tokens += event.output_tokens.unwrap_or(0);
        summary.total_tokens += event
            .total_tokens
            .unwrap_or_else(|| event.input_tokens.unwrap_or(0) + event.output_tokens.unwrap_or(0));
        summary.reasoning_tokens += event.reasoning_tokens.unwrap_or(0);
        summary.cache_read_tokens += event.cache_read_tokens.unwrap_or(0);
        summary.cache_write_tokens += event.cache_write_tokens.unwrap_or(0);
        if !event.missing_usage {
            summary.latest_input_tokens = event.input_tokens;
            summary.latest_total_tokens = event.total_tokens.or_else(|| {
                Some(event.input_tokens.unwrap_or(0) + event.output_tokens.unwrap_or(0))
            });
        }
        summary.latest_created_at = Some(event.created_at.clone());
    }
    summary
}

async fn latest_real_input_tokens_for_conversation(
    state: &AppState,
    conversation_id: &str,
) -> Option<u64> {
    let db_path = { state.lock().await.db_path.clone() };
    let events = if db_path.as_os_str().is_empty() {
        state
            .lock()
            .await
            .usage_events_by_conversation_id
            .get(conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_usage_events_db(&db_path, conversation_id).unwrap_or_default()
    };
    events
        .iter()
        .rev()
        .find(|event| !event.missing_usage && event.input_tokens.is_some())
        .and_then(|event| event.input_tokens)
}

fn save_openrouter_catalog_db(
    path: &PathBuf,
    catalog: &[OpenRouterCatalogModel],
) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let mut conn = open_database(path)?;
    let tx = conn
        .transaction()
        .map_err(|error| format!("Failed to start catalog transaction: {error}"))?;
    tx.execute("DELETE FROM openrouter_model_catalog", [])
        .map_err(|error| format!("Failed to clear OpenRouter catalog: {error}"))?;
    for model in catalog {
        tx.execute(
            r#"
            INSERT INTO openrouter_model_catalog
            (id, name, context_length, max_completion_tokens, pricing_json, fetched_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6)
            "#,
            params![
                model.id,
                model.name,
                model.context_length.map(i64::from),
                model.max_completion_tokens.map(i64::from),
                serde_json::to_string(&model.pricing).unwrap_or_else(|_| "{}".into()),
                model.fetched_at,
            ],
        )
        .map_err(|error| format!("Failed to save OpenRouter catalog model: {error}"))?;
    }
    tx.commit()
        .map_err(|error| format!("Failed to commit OpenRouter catalog: {error}"))?;
    Ok(())
}

fn load_openrouter_catalog_db(path: &PathBuf) -> Result<Vec<OpenRouterCatalogModel>, String> {
    if path.as_os_str().is_empty() || !path.exists() {
        return Ok(Vec::new());
    }
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM openrouter_model_catalog ORDER BY id ASC")
        .map_err(|error| format!("Failed to prepare OpenRouter catalog query: {error}"))?;
    let rows = stmt
        .query_map([], row_to_catalog_model)
        .map_err(|error| format!("Failed to query OpenRouter catalog: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read OpenRouter catalog: {error}"))
}

fn log_trace_write_error(app: &AppHandle, node: &TraceNode, error: String) {
    write_app_debug_log(
        app,
        "trace_node.save_error",
        json!({
            "traceNodeId": &node.id,
            "traceId": &node.trace_id,
            "conversationId": &node.conversation_id,
            "runId": &node.run_id,
            "messageId": &node.message_id,
            "parentId": &node.parent_id,
            "nodeType": &node.node_type,
            "error": error,
        }),
    );
}

fn list_trace_nodes_db(path: &PathBuf, conversation_id: &str) -> Result<Vec<TraceNode>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare("SELECT * FROM trace_nodes WHERE conversation_id = ?1 ORDER BY started_at ASC")
        .map_err(|error| format!("Failed to prepare trace query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_trace_node)
        .map_err(|error| format!("Failed to query trace nodes: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read trace nodes: {error}"))
}

fn search_trace_nodes_db(
    path: &PathBuf,
    query: &str,
    limit: i64,
    offset: i64,
) -> Result<TraceSearchResult, String> {
    let conn = open_database(path)?;
    let limit = limit.clamp(1, 100);
    let offset = offset.max(0);
    let needle = query.trim().to_lowercase();
    let pattern = format!("%{}%", needle.replace('%', "\\%").replace('_', "\\_"));
    let count_sql = r#"
        SELECT COUNT(*) FROM (
            SELECT tn.run_id
            FROM trace_nodes tn
            JOIN conversations c ON c.id = tn.conversation_id
            WHERE tn.run_id IS NOT NULL
              AND (
                ?1 = ''
                OR lower(tn.id) LIKE ?1 ESCAPE '\'
                OR lower(tn.trace_id) LIKE ?1 ESCAPE '\'
                OR lower(COALESCE(tn.run_id, '')) LIKE ?1 ESCAPE '\'
                OR lower(COALESCE(tn.message_id, '')) LIKE ?1 ESCAPE '\'
                OR lower(COALESCE(tn.related_id, '')) LIKE ?1 ESCAPE '\'
                OR lower(tn.label) LIKE ?1 ESCAPE '\'
                OR lower(c.title) LIKE ?1 ESCAPE '\'
                OR EXISTS (
                    SELECT 1 FROM messages m
                    WHERE m.conversation_id = tn.conversation_id
                      AND lower(m.content) LIKE ?1 ESCAPE '\'
                )
              )
            GROUP BY tn.run_id
        )
    "#;
    let total = conn
        .query_row(count_sql, params![pattern], |row| row.get::<_, i64>(0))
        .map_err(|error| format!("Failed to count trace search results: {error}"))?;

    let run_sql = r#"
        SELECT tn.run_id, tn.conversation_id, MAX(tn.started_at) AS latest
        FROM trace_nodes tn
        JOIN conversations c ON c.id = tn.conversation_id
        WHERE tn.run_id IS NOT NULL
          AND (
            ?1 = ''
            OR lower(tn.id) LIKE ?1 ESCAPE '\'
            OR lower(tn.trace_id) LIKE ?1 ESCAPE '\'
            OR lower(COALESCE(tn.run_id, '')) LIKE ?1 ESCAPE '\'
            OR lower(COALESCE(tn.message_id, '')) LIKE ?1 ESCAPE '\'
            OR lower(COALESCE(tn.related_id, '')) LIKE ?1 ESCAPE '\'
            OR lower(tn.label) LIKE ?1 ESCAPE '\'
            OR lower(c.title) LIKE ?1 ESCAPE '\'
            OR EXISTS (
                SELECT 1 FROM messages m
                WHERE m.conversation_id = tn.conversation_id
                  AND lower(m.content) LIKE ?1 ESCAPE '\'
            )
          )
        GROUP BY tn.run_id, tn.conversation_id
        ORDER BY latest DESC
        LIMIT ?2 OFFSET ?3
    "#;
    let mut stmt = conn
        .prepare(run_sql)
        .map_err(|error| format!("Failed to prepare trace search query: {error}"))?;
    let run_rows = stmt
        .query_map(params![pattern, limit, offset], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })
        .map_err(|error| format!("Failed to query trace search runs: {error}"))?;
    let runs = run_rows
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read trace search runs: {error}"))?;

    let mut items = Vec::new();
    for (run_id, conversation_id) in runs {
        let conversation = conn
            .query_row(
                "SELECT * FROM conversations WHERE id = ?1",
                params![conversation_id],
                row_to_conversation,
            )
            .map_err(|error| format!("Failed to read trace conversation: {error}"))?;
        let mut node_stmt = conn
            .prepare("SELECT * FROM trace_nodes WHERE run_id = ?1 ORDER BY started_at ASC")
            .map_err(|error| format!("Failed to prepare trace nodes query: {error}"))?;
        let node_rows = node_stmt
            .query_map(params![run_id], row_to_trace_node)
            .map_err(|error| format!("Failed to query trace nodes: {error}"))?;
        let nodes = node_rows
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| format!("Failed to read trace nodes: {error}"))?;
        items.push(TraceSearchRun {
            conversation,
            nodes,
        });
    }

    Ok(TraceSearchResult {
        items,
        total,
        limit,
        offset,
    })
}

fn list_option_confirmations_db(
    path: &PathBuf,
    conversation_id: &str,
) -> Result<Vec<OptionConfirmationEvent>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT * FROM option_confirmations WHERE conversation_id = ?1 ORDER BY created_at ASC",
        )
        .map_err(|error| format!("Failed to prepare option confirmation query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], row_to_option_confirmation)
        .map_err(|error| format!("Failed to query option confirmations: {error}"))?;
    rows.collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("Failed to read option confirmations: {error}"))
}

fn cancel_unresolved_option_confirmations_db(path: &PathBuf) -> Result<(), String> {
    let timestamp = now();
    let conn = open_database(path)?;
    conn.execute(
        "UPDATE option_confirmations SET cancelled = 1, resolved_at = ?1 WHERE resolved_at IS NULL",
        params![timestamp],
    )
    .map_err(|error| format!("Failed to cancel interrupted option confirmations: {error}"))?;
    Ok(())
}

fn active_document_collection_ids_db(
    path: &PathBuf,
    conversation_id: &str,
) -> Result<HashSet<String>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare(
            "SELECT DISTINCT collection_id FROM document_activities WHERE conversation_id = ?1 AND collection_id IS NOT NULL ORDER BY created_at ASC",
        )
        .map_err(|error| format!("Failed to prepare active document scope query: {error}"))?;
    let rows = stmt
        .query_map(params![conversation_id], |row| row.get::<_, String>(0))
        .map_err(|error| format!("Failed to query active document scope: {error}"))?;
    rows.collect::<Result<HashSet<_>, _>>()
        .map_err(|error| format!("Failed to read active document scope: {error}"))
}

fn scoped_document_collection_ids(
    active_scope: &HashSet<String>,
    requested: Option<Vec<String>>,
) -> (Option<Vec<String>>, bool) {
    if active_scope.is_empty() {
        return (requested, false);
    }
    let scoped = match requested {
        Some(ids) if !ids.is_empty() => ids
            .into_iter()
            .filter(|collection_id| active_scope.contains(collection_id))
            .collect::<Vec<_>>(),
        _ => active_scope.iter().cloned().collect::<Vec<_>>(),
    };
    (Some(scoped), true)
}

fn collection_allowed_by_scope(active_scope: &HashSet<String>, collection_id: &str) -> bool {
    active_scope.is_empty() || active_scope.contains(collection_id)
}

fn document_scope_blocked_response(collection_id: &str) -> String {
    json!({
        "blocked": true,
        "reason": "outside_active_document_scope",
        "collectionId": collection_id,
        "message": "This conversation already has active document collections. Use documents in the active collection scope, or create/select the intended collection before reading or writing unrelated library documents."
    })
    .to_string()
}

fn fts_query(value: &str) -> String {
    value
        .split_whitespace()
        .map(|part| part.trim_matches(|ch: char| !ch.is_alphanumeric()))
        .filter(|part| !part.is_empty())
        .map(|part| format!("\"{}\"", part.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn search_documents_db(path: &PathBuf, input: DocumentSearchInput) -> Result<Value, String> {
    let query = fts_query(&input.query);
    if query.is_empty() {
        return Err("Document search query is required.".into());
    }
    let limit = input.limit.unwrap_or(5).clamp(1, 10) as i64;
    let conn = open_database(path)?;
    let sql = r#"
        SELECT f.chunk_id, f.document_id, f.collection_id, d.title, c.name,
               snippet(document_chunks_fts, 5, '', '', ' ... ', 24) AS snippet,
               bm25(document_chunks_fts) AS score
        FROM document_chunks_fts f
        JOIN documents d ON d.id = f.document_id
        JOIN document_collections c ON c.id = f.collection_id
        WHERE document_chunks_fts MATCH ?1
          AND d.deleted_at IS NULL
        ORDER BY score ASC
        LIMIT ?2
        "#;
    let mut results = Vec::new();
    let collection_ids = input.collection_ids.unwrap_or_default();
    let collection_filter = collection_ids
        .iter()
        .cloned()
        .into_iter()
        .collect::<HashSet<_>>();
    let fetch_limit = if collection_filter.is_empty() {
        limit
    } else {
        limit * 4
    };
    let mut stmt = conn
        .prepare(sql)
        .map_err(|error| format!("Failed to prepare document search: {error}"))?;
    let rows = stmt
        .query_map(params![query, fetch_limit], |row| {
            Ok((
                row.get::<_, String>(2)?,
                json!({
                    "chunkId": row.get::<_, String>(0)?,
                    "documentId": row.get::<_, String>(1)?,
                    "collectionId": row.get::<_, String>(2)?,
                    "title": row.get::<_, String>(3)?,
                    "collectionName": row.get::<_, String>(4)?,
                    "snippet": row.get::<_, String>(5)?,
                    "score": row.get::<_, f64>(6)?,
                }),
            ))
        })
        .map_err(|error| format!("Failed to search documents: {error}"))?;
    for row in rows {
        let (collection_id, value) =
            row.map_err(|error| format!("Failed to read search result: {error}"))?;
        if collection_filter.is_empty() || collection_filter.contains(&collection_id) {
            results.push(value);
        }
        if results.len() >= limit as usize {
            break;
        }
    }
    if results.is_empty() {
        let fallback = list_document_summaries_db(path, Some(&collection_ids), limit as usize)?;
        return Ok(json!({
            "matches": [],
            "fallbackDocuments": fallback,
            "note": "No exact full-text matches. Showing available documents so the model can choose read_document by id."
        }));
    }
    Ok(json!({ "matches": results }))
}

fn read_document_for_llm_db(
    path: &PathBuf,
    input: DocumentReadInput,
    default_max_chars: usize,
) -> Result<Value, String> {
    let document = load_document_db(path, &input.document_id)?
        .ok_or_else(|| "Document not found.".to_string())?;
    if document.deleted_at.is_some() {
        return Err("Document has been deleted.".into());
    }
    let mode = input.mode.unwrap_or_else(|| "summary".into());
    let max_chars = input
        .max_chars
        .unwrap_or(default_max_chars)
        .clamp(200, 12000);
    if mode == "full" {
        let mut content = document.content.clone();
        if content.chars().count() > max_chars {
            content = content.chars().take(max_chars).collect::<String>();
        }
        return Ok(json!({
            "documentId": document.id,
            "title": document.title,
            "mode": "full",
            "truncated": document.content.chars().count() > max_chars,
            "content": content,
        }));
    }
    if mode == "chunks" {
        let conn = open_database(path)?;
        let mut stmt = conn.prepare(
            "SELECT id, position, heading, content, token_estimate FROM document_chunks WHERE document_id = ?1 ORDER BY position ASC",
        )
        .map_err(|error| format!("Failed to prepare document chunks: {error}"))?;
        let chunk_ids = input
            .chunk_ids
            .unwrap_or_default()
            .into_iter()
            .collect::<HashSet<_>>();
        let heading_filter = input
            .heading
            .map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty());
        let offset = input.offset.unwrap_or(0);
        let limit = input.limit.unwrap_or(6).clamp(1, 12);
        let rows = stmt
            .query_map(params![document.id], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                ))
            })
            .map_err(|error| format!("Failed to query document chunks: {error}"))?;
        let mut chunks = Vec::new();
        let mut matched = 0_usize;
        let per_chunk_limit = (max_chars / limit.max(1)).clamp(200, 4000);
        for row in rows {
            let (chunk_id, position, heading, content, token_estimate) =
                row.map_err(|error| format!("Failed to read document chunk: {error}"))?;
            if !chunk_ids.is_empty() && !chunk_ids.contains(&chunk_id) {
                continue;
            }
            if let Some(filter) = &heading_filter {
                let heading = heading.clone().unwrap_or_default().to_lowercase();
                if !heading.contains(filter) {
                    continue;
                }
            }
            if matched < offset {
                matched += 1;
                continue;
            }
            if chunks.len() >= limit {
                break;
            }
            matched += 1;
            let truncated = content.chars().count() > per_chunk_limit;
            chunks.push(json!({
                "chunkId": chunk_id,
                "position": position,
                "heading": heading,
                "content": content.chars().take(per_chunk_limit).collect::<String>(),
                "truncated": truncated,
                "tokenEstimate": token_estimate,
            }));
        }
        return Ok(json!({
            "documentId": document.id,
            "title": document.title,
            "mode": "chunks",
            "summary": document.summary,
            "stats": document_stats_json(path, &document),
            "chunks": chunks,
            "headings": document_headings_json(path, &document.id),
        }));
    }
    Ok(document_summary_for_llm(path, &document))
}

fn list_document_summaries_db(
    path: &PathBuf,
    collection_ids: Option<&[String]>,
    limit: usize,
) -> Result<Vec<Value>, String> {
    let conn = open_database(path)?;
    let mut stmt = conn
        .prepare(
            r#"
            SELECT d.id, d.collection_id, c.name, d.title, d.summary, length(d.content), d.created_at
            FROM documents d
            JOIN document_collections c ON c.id = d.collection_id
            WHERE d.deleted_at IS NULL
            ORDER BY d.created_at ASC
            LIMIT ?1
            "#,
        )
        .map_err(|error| format!("Failed to prepare document summary query: {error}"))?;
    let filter = collection_ids
        .unwrap_or(&[])
        .iter()
        .cloned()
        .collect::<HashSet<_>>();
    let rows = stmt
        .query_map(params![(limit.max(1) * 4) as i64], |row| {
            Ok((
                row.get::<_, String>(1)?,
                json!({
                    "documentId": row.get::<_, String>(0)?,
                    "collectionId": row.get::<_, String>(1)?,
                    "collectionName": row.get::<_, String>(2)?,
                    "title": row.get::<_, String>(3)?,
                    "summary": row.get::<_, Option<String>>(4)?,
                    "contentChars": row.get::<_, i64>(5)?,
                    "createdAt": row.get::<_, String>(6)?,
                }),
            ))
        })
        .map_err(|error| format!("Failed to query document summaries: {error}"))?;
    let mut items = Vec::new();
    for row in rows {
        let (collection_id, item) =
            row.map_err(|error| format!("Failed to read document summary: {error}"))?;
        if filter.is_empty() || filter.contains(&collection_id) {
            items.push(item);
        }
        if items.len() >= limit {
            break;
        }
    }
    Ok(items)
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

fn messages_for_history_action(
    messages: &[Message],
    message_id: &str,
) -> Result<Vec<Message>, String> {
    let target = messages
        .iter()
        .find(|message| message.id == message_id)
        .ok_or_else(|| "Message not found".to_string())?;
    Ok(messages
        .iter()
        .filter(|message| {
            if target.role == "user" {
                message.sequence < target.sequence
            } else {
                message.sequence <= target.sequence
            }
        })
        .cloned()
        .collect())
}

fn filter_artifacts_for_messages(
    retained_messages: &[Message],
    runs: Vec<ChatRun>,
    tool_calls: Vec<ToolCall>,
    task_list: Option<TaskList>,
    subagent_runs: Vec<SubagentRun>,
) -> (
    Vec<ChatRun>,
    Vec<ToolCall>,
    Option<TaskList>,
    Vec<SubagentRun>,
) {
    let retained_message_ids: HashSet<String> = retained_messages
        .iter()
        .map(|message| message.id.clone())
        .collect();
    let retained_run_ids: HashSet<String> = retained_messages
        .iter()
        .filter_map(|message| message.run_id.clone())
        .collect();
    let retained_runs = runs
        .into_iter()
        .filter(|run| retained_run_ids.contains(&run.id))
        .collect();
    let retained_tool_calls = tool_calls
        .into_iter()
        .filter(|tool_call| retained_message_ids.contains(&tool_call.message_id))
        .collect();
    let retained_subagent_runs = subagent_runs
        .into_iter()
        .filter(|run| retained_message_ids.contains(&run.message_id))
        .collect();
    let retained_task_list = task_list.filter(|list| {
        list.message_id
            .as_ref()
            .is_some_and(|message_id| retained_message_ids.contains(message_id))
            || retained_run_ids.contains(&list.last_run_id)
    });
    (
        retained_runs,
        retained_tool_calls,
        retained_task_list,
        retained_subagent_runs,
    )
}

fn delete_conversation_artifacts_db(path: &PathBuf, conversation_id: &str) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let conn = open_database(path)?;
    conn.execute(
        "DELETE FROM trace_nodes WHERE conversation_id = ?1",
        params![conversation_id],
    )
    .map_err(|error| format!("Failed to delete trace nodes: {error}"))?;
    conn.execute(
        "DELETE FROM usage_events WHERE conversation_id = ?1",
        params![conversation_id],
    )
    .map_err(|error| format!("Failed to delete usage events: {error}"))?;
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
        "DELETE FROM subagent_runs WHERE conversation_id = ?1",
        params![conversation_id],
    )
    .map_err(|error| format!("Failed to delete subagent runs: {error}"))?;
    conn.execute(
        "DELETE FROM option_confirmations WHERE conversation_id = ?1",
        params![conversation_id],
    )
    .map_err(|error| format!("Failed to delete option confirmations: {error}"))?;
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
    Ok(())
}

fn persist_conversation_snapshot_db(
    path: &PathBuf,
    conversation: &Conversation,
    messages: &[Message],
    runs: &[ChatRun],
    tool_calls: &[ToolCall],
    task_list: &Option<TaskList>,
    subagent_runs: &[SubagentRun],
) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    insert_conversation_db(path, conversation)?;
    delete_conversation_artifacts_db(path, &conversation.id)?;
    for message in messages {
        insert_message_db(path, message)?;
    }
    for run in runs {
        insert_run_db(path, run)?;
    }
    for tool_call in tool_calls {
        insert_tool_call_db(path, tool_call)?;
    }
    if let Some(task_list) = task_list {
        insert_task_list_db(path, task_list)?;
    }
    for run in subagent_runs {
        upsert_subagent_run_db(path, run)?;
    }
    Ok(())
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

fn latest_run_was_max_turn_interruption(runs: impl IntoIterator<Item = ChatRun>) -> bool {
    runs.into_iter()
        .filter(|run| run.status == "error")
        .max_by(|left, right| left.created_at.cmp(&right.created_at))
        .and_then(|run| run.error)
        .is_some_and(|error| is_max_turn_error(&error))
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
    conn.execute(
        "UPDATE subagent_runs SET status = 'cancelled', error = COALESCE(error, 'Generation interrupted.'), finished_at = ?1 WHERE status IN ('queued', 'running')",
        params![timestamp],
    )
    .map_err(|error| format!("Failed to mark interrupted subagent runs: {error}"))?;
    Ok(())
}

fn load_providers_from_disk(app: &AppHandle) -> Result<Vec<ProviderConfig>, String> {
    let path = provider_store_path(app)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let contents =
        fs::read_to_string(path).map_err(|error| format!("Failed to read providers: {error}"))?;
    let providers: Vec<ProviderConfig> = serde_json::from_str(&contents)
        .map_err(|error| format!("Failed to parse providers: {error}"))?;
    Ok(providers
        .into_iter()
        .map(normalize_provider_config)
        .collect())
}

fn save_providers_to_disk(app: &AppHandle, providers: &[ProviderConfig]) -> Result<(), String> {
    let path = provider_store_path(app)?;
    let contents = serde_json::to_string_pretty(providers)
        .map_err(|error| format!("Failed to encode providers: {error}"))?;
    fs::write(path, contents).map_err(|error| format!("Failed to save providers: {error}"))
}

fn load_system_config_from_disk(app: &AppHandle) -> Result<SystemConfig, String> {
    let path = system_config_store_path(app)?;
    if !path.exists() {
        return Ok(default_system_config());
    }
    let contents = fs::read_to_string(path)
        .map_err(|error| format!("Failed to read system config: {error}"))?;
    let payload: SystemConfigPayload = serde_json::from_str(&contents)
        .map_err(|error| format!("Failed to parse system config: {error}"))?;
    normalize_system_config(payload)
}

fn save_system_config_to_disk(app: &AppHandle, config: &SystemConfig) -> Result<(), String> {
    let path = system_config_store_path(app)?;
    let contents = serde_json::to_string_pretty(config)
        .map_err(|error| format!("Failed to encode system config: {error}"))?;
    fs::write(path, contents).map_err(|error| format!("Failed to save system config: {error}"))
}

#[derive(Debug, Deserialize)]
struct OpenRouterModelsResponse {
    data: Vec<OpenRouterModelResponseItem>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterModelResponseItem {
    id: String,
    name: Option<String>,
    context_length: Option<u32>,
    top_provider: Option<OpenRouterTopProvider>,
    pricing: Option<HashMap<String, String>>,
}

#[derive(Debug, Deserialize)]
struct OpenRouterTopProvider {
    max_completion_tokens: Option<u32>,
}

fn openrouter_price_per_million(
    pricing: &Option<HashMap<String, String>>,
    key: &str,
) -> Option<f64> {
    pricing
        .as_ref()
        .and_then(|items| items.get(key))
        .and_then(|value| value.parse::<f64>().ok())
        .map(|value| value * 1_000_000.0)
}

async fn fetch_openrouter_catalog() -> Result<Vec<OpenRouterCatalogModel>, String> {
    let fetched_at = now();
    let response = reqwest::Client::new()
        .get("https://openrouter.ai/api/v1/models")
        .header("Accept", "application/json")
        .send()
        .await
        .map_err(|error| format!("Failed to fetch OpenRouter model catalog: {error}"))?
        .error_for_status()
        .map_err(|error| format!("OpenRouter model catalog request failed: {error}"))?
        .json::<OpenRouterModelsResponse>()
        .await
        .map_err(|error| format!("Failed to parse OpenRouter model catalog: {error}"))?;
    Ok(response
        .data
        .into_iter()
        .map(|item| OpenRouterCatalogModel {
            id: item.id,
            name: item.name,
            context_length: item.context_length,
            max_completion_tokens: item
                .top_provider
                .and_then(|provider| provider.max_completion_tokens),
            pricing: ModelPricing {
                input: openrouter_price_per_million(&item.pricing, "prompt"),
                output: openrouter_price_per_million(&item.pricing, "completion"),
                cache_read: openrouter_price_per_million(&item.pricing, "input_cache_read"),
                cache_write: openrouter_price_per_million(&item.pricing, "input_cache_write"),
                reasoning: openrouter_price_per_million(&item.pricing, "reasoning"),
            },
            fetched_at: fetched_at.clone(),
        })
        .collect())
}

fn normalized_model_suffix(value: &str) -> String {
    value.rsplit('/').next().unwrap_or(value).trim().to_string()
}

fn compact_model_match_key(value: &str) -> String {
    value
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .flat_map(|ch| ch.to_lowercase())
        .collect()
}

fn provider_prefix_candidates(provider: &ProviderConfig) -> Vec<String> {
    let mut values = vec![
        provider.provider_type.clone(),
        provider.id.clone(),
        provider.label.clone(),
    ];
    if let Some(base_url) = &provider.base_url {
        let without_scheme = base_url
            .split_once("://")
            .map(|(_, rest)| rest)
            .unwrap_or(base_url);
        let host = without_scheme.split('/').next().unwrap_or(without_scheme);
        values.extend(
            host.split('.')
                .filter(|part| {
                    !matches!(
                        *part,
                        "api" | "www" | "com" | "cn" | "ai" | "io" | "net" | "org" | "v1" | "v2"
                    )
                })
                .map(str::to_string),
        );
    }
    values
        .into_iter()
        .map(|value| compact_model_match_key(&value))
        .filter(|value| !value.is_empty() && value != "openrouter")
        .fold(Vec::<String>::new(), |mut values, value| {
            if !values.contains(&value) {
                values.push(value);
            }
            values
        })
}

fn choose_catalog_match<'a>(
    provider: &ProviderConfig,
    model_id: &str,
    catalog: &'a [OpenRouterCatalogModel],
) -> (Option<&'a OpenRouterCatalogModel>, &'static str) {
    if let Some(model) = catalog.iter().find(|item| item.id == model_id) {
        return (Some(model), "matched");
    }
    let suffix = normalized_model_suffix(model_id);
    let exact_suffix_matches = catalog
        .iter()
        .filter(|item| normalized_model_suffix(&item.id) == suffix)
        .collect::<Vec<_>>();
    if exact_suffix_matches.len() == 1 {
        return (exact_suffix_matches.first().copied(), "matched");
    }
    if exact_suffix_matches.len() > 1 {
        let prefix_candidates = provider_prefix_candidates(provider);
        if !prefix_candidates.is_empty() {
            let preferred = exact_suffix_matches
                .iter()
                .copied()
                .filter(|item| {
                    let prefix = item.id.split('/').next().unwrap_or_default();
                    let compact_prefix = compact_model_match_key(prefix);
                    prefix_candidates.iter().any(|candidate| {
                        compact_prefix == *candidate
                            || compact_prefix.contains(candidate)
                            || candidate.contains(&compact_prefix)
                    })
                })
                .collect::<Vec<_>>();
            if preferred.len() == 1 {
                return (preferred.first().copied(), "matched");
            }
        }
        return (None, "conflict");
    }
    let suffix_lower = suffix.to_ascii_lowercase();
    let lower_matches = catalog
        .iter()
        .filter(|item| normalized_model_suffix(&item.id).to_ascii_lowercase() == suffix_lower)
        .collect::<Vec<_>>();
    if lower_matches.len() == 1 {
        return (lower_matches.first().copied(), "matched");
    }
    if lower_matches.len() > 1 {
        return (None, "conflict");
    }
    let compact_suffix = compact_model_match_key(&suffix);
    if compact_suffix.is_empty() {
        return (None, "unmatched");
    }
    let compact_matches = catalog
        .iter()
        .filter(|item| {
            compact_model_match_key(&normalized_model_suffix(&item.id)) == compact_suffix
        })
        .collect::<Vec<_>>();
    if compact_matches.len() == 1 {
        return (compact_matches.first().copied(), "matched");
    }
    if compact_matches.len() > 1 {
        return (None, "conflict");
    }
    (None, "unmatched")
}

fn apply_catalog_to_model_config(
    provider: &ProviderConfig,
    model_id: &str,
    config: &mut ProviderModelConfig,
    catalog: &[OpenRouterCatalogModel],
    force: bool,
) {
    let (matched, status) = choose_catalog_match(provider, model_id, catalog);
    config.catalog_match_status = Some(status.into());
    if status == "conflict" {
        config.catalog_matched_model_id = None;
        return;
    }
    let Some(model) = matched else {
        config.catalog_matched_model_id = None;
        return;
    };
    config.catalog_matched_model_id = Some(model.id.clone());
    if force || config.context_length.is_none() {
        config.context_length = model.context_length;
    }
    if force || config.max_completion_tokens.is_none() {
        config.max_completion_tokens = model.max_completion_tokens;
    }
    if force || config.pricing_source != "manual" {
        config.pricing = model.pricing.clone();
        config.pricing_source = "openrouter_default".into();
    }
}

fn match_providers_with_catalog(
    providers: &[ProviderConfig],
    catalog: &[OpenRouterCatalogModel],
    force: bool,
) -> (Vec<ProviderConfig>, usize, usize) {
    let mut matched_count = 0;
    let mut conflict_count = 0;
    let providers = providers
        .iter()
        .cloned()
        .map(|mut provider| {
            let model_ids = if provider.model_ids.is_empty() {
                vec![provider.default_model.clone()]
            } else {
                provider.model_ids.clone()
            };
            for model_id in model_ids {
                let mut config = model_config_for_provider_model(&provider, &model_id);
                apply_catalog_to_model_config(&provider, &model_id, &mut config, catalog, force);
                if config.catalog_match_status.as_deref() == Some("matched") {
                    matched_count += 1;
                } else if config.catalog_match_status.as_deref() == Some("conflict") {
                    conflict_count += 1;
                }
                provider.model_configs.insert(model_id, config);
            }
            normalize_provider_config(provider)
        })
        .collect();
    (providers, matched_count, conflict_count)
}

async fn current_or_fetch_openrouter_catalog(
    app: &AppHandle,
    state: &AppState,
) -> Result<Vec<OpenRouterCatalogModel>, String> {
    let (existing, db_path) = {
        let state = state.lock().await;
        (state.openrouter_catalog.clone(), state.db_path.clone())
    };
    if !existing.is_empty() {
        return Ok(existing);
    }
    let catalog = fetch_openrouter_catalog().await?;
    if !db_path.as_os_str().is_empty() {
        save_openrouter_catalog_db(&db_path, &catalog)?;
    }
    {
        let mut state = state.lock().await;
        if state.openrouter_catalog.is_empty() {
            state.openrouter_catalog = catalog.clone();
            let (providers, _, _) = match_providers_with_catalog(&state.providers, &catalog, false);
            state.providers = providers;
            save_providers_to_disk(app, &state.providers)?;
        }
        Ok(state.openrouter_catalog.clone())
    }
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

fn mcp_servers_store_exists(app: &AppHandle) -> Result<bool, String> {
    Ok(mcp_store_path(app)?.exists())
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
        system_config: default_system_config(),
        agents: builtin_agents(),
        conversations: vec![starter],
        messages: HashMap::from([("conv_starter".into(), Vec::new())]),
        task_lists_by_conversation_id: HashMap::new(),
        subagent_runs_by_conversation_id: HashMap::new(),
        document_activities_by_conversation_id: HashMap::new(),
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
        option_confirmations_by_conversation_id: HashMap::new(),
        option_confirmation_senders: HashMap::new(),
        trace_nodes_by_conversation_id: HashMap::new(),
        usage_events_by_conversation_id: HashMap::new(),
        openrouter_catalog: Vec::new(),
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

fn infer_orchestration_intent(
    prompt: &str,
    quick_panel_mcp_enabled: Option<bool>,
) -> OrchestrationIntent {
    let normalized = prompt.trim().to_lowercase();
    if quick_panel_mcp_enabled.is_some() && !explicit_deep_orchestration_request(&normalized) {
        return OrchestrationIntent::Quick;
    }
    if looks_like_complex_task(&normalized) {
        OrchestrationIntent::Complex
    } else {
        OrchestrationIntent::Simple
    }
}

fn explicit_deep_orchestration_request(prompt: &str) -> bool {
    [
        "deep",
        "thorough",
        "comprehensive",
        "parallel",
        "subagent",
        "sub-agent",
        "delegate",
        "orchestrate",
        "break down",
        "规划",
        "拆分",
        "并行",
        "子智能体",
        "深入",
        "全面",
    ]
    .iter()
    .any(|needle| prompt.contains(needle))
}

fn looks_like_complex_task(prompt: &str) -> bool {
    if prompt.chars().count() > 900 {
        return true;
    }
    let action_hits = [
        "implement",
        "refactor",
        "migrate",
        "debug",
        "investigate",
        "review",
        "audit",
        "research",
        "compare",
        "design",
        "plan",
        "build",
        "fix",
        "optimize",
        "create",
        "generate",
        "summarize",
        "analyze",
        "实现",
        "重构",
        "迁移",
        "调试",
        "排查",
        "审查",
        "研究",
        "比较",
        "设计",
        "规划",
        "构建",
        "修复",
        "优化",
        "创建",
        "生成",
        "总结",
        "分析",
    ]
    .iter()
    .filter(|needle| prompt.contains(**needle))
    .count();
    let scope_hits = [
        "multiple",
        "several",
        "end-to-end",
        "codebase",
        "tests",
        "docs",
        "document",
        "architecture",
        "workflow",
        "并且",
        "同时",
        "多个",
        "一整套",
        "代码库",
        "测试",
        "文档",
        "架构",
        "工作流",
    ]
    .iter()
    .filter(|needle| prompt.contains(**needle))
    .count();
    action_hits >= 2
        || (action_hits >= 1 && scope_hits >= 1)
        || explicit_deep_orchestration_request(prompt)
}

fn build_prompt_context(
    mode: PromptMode,
    tool_access: &str,
    mcp_tool_count: usize,
    option_confirmation_enabled: bool,
    orchestration_intent: OrchestrationIntent,
    recovering_from_max_turns: bool,
) -> PromptContext {
    let access = normalize_tool_access(tool_access).to_string();
    let mut enabled_builtin_tools = HashSet::new();
    if access == "all" {
        enabled_builtin_tools.insert(BuiltinToolPolicy::TaskList);
        enabled_builtin_tools.insert(BuiltinToolPolicy::Subagents);
    }
    if option_confirmation_enabled {
        enabled_builtin_tools.insert(BuiltinToolPolicy::Confirmation);
    }
    if access == "readOnly" || access == "all" {
        enabled_builtin_tools.insert(BuiltinToolPolicy::DocumentLibrary);
    }
    PromptContext {
        mode,
        tool_access: access,
        enabled_builtin_tools,
        enabled_mcp_tools: mcp_tool_count > 0,
        option_confirmation_enabled,
        document_write_enabled: normalize_tool_access(tool_access) == "all",
        orchestration_intent,
        recovering_from_max_turns,
    }
}

fn prompt_module(id: &'static str, priority: u16, content: &'static str) -> PromptModule {
    PromptModule {
        id,
        priority,
        content,
    }
}

fn prompt_modules_for_context(ctx: &PromptContext) -> Vec<PromptModule> {
    let mut modules = vec![prompt_module(
        "base_agent_policy",
        100,
        "When you need to use tools, first write a short sentence describing what you are about to do and why. Then request the tool call. After the tool result is returned, continue with the final answer. Do not silently call tools while showing no assistant text.\n\nClassify the user's request pragmatically. For simple requests, answer directly without creating task lists, subagents, or documents. For complex work, plan briefly, split independent work where useful, and converge on a final answer. If the run reaches a tool-turn limit, return a visible status: what is done, what remains, and the best next step.",
    )];

    match ctx.mode {
        PromptMode::Quick => modules.push(prompt_module(
            "quick_reply_policy",
            180,
            "This is the quick reply surface. Prefer a short direct answer and avoid proactive task lists, document writes, or subagent delegation unless the user explicitly asks for deep, parallel, or durable work.",
        )),
        PromptMode::Subagent => modules.push(prompt_module(
            "subagent_worker_policy",
            180,
            "You are a temporary runtime subagent. Work only on the assigned task and context. Do not create generic or recursive subagents. Return a structured result with: summary, artifact refs, assumptions, risks, and nextUse. If the output is long and document write tools are available, write it to the document library and return only a concise summary plus document id.",
        )),
        PromptMode::Main => {
            if ctx.orchestration_intent == OrchestrationIntent::Complex {
                modules.push(prompt_module(
                    "main_orchestrator_policy",
                    180,
                    "This run is complex. Start with a brief execution plan. If multiple independent subtasks exist and delegate_subagents is available, launch them in the same delegate_subagents call so they run in parallel. Use dependsOn only for real dependencies. Keep main-agent work focused on planning, coordination, integration, and final synthesis; do not create broad subagents that duplicate the main agent's role.",
                ));
            }
        }
    }

    if ctx.mode == PromptMode::Main && ctx.recovering_from_max_turns {
        modules.push(prompt_module(
            "max_turn_recovery_policy",
            215,
            "The previous run in this conversation was interrupted by the maximum tool-turn limit, not by task completion. Treat the current user message as a request to recover and continue unless it clearly changes direction. First inspect and reuse the existing task list and document/subagent artifacts; update the task list before doing substantial new work. Do not restart planning from scratch, do not duplicate completed subagent/document work, and explicitly continue from unfinished items.",
        ));
    }

    if ctx
        .enabled_builtin_tools
        .contains(&BuiltinToolPolicy::TaskList)
        && ctx.mode != PromptMode::Quick
    {
        modules.push(prompt_module(
            "tasklist_policy",
            300,
            "Use update_task_list only for your own multi-step agent execution work: implementation plans, investigation checklists, progress tracking, or task breakdowns that you will actively execute or update. If you will use it, call update_task_list early, before delegating subagents or doing substantial work. Do not call it for the user's personal TODOs, ordinary lists, recipes, study plans, or simple step-by-step answers.",
        ));
    }
    if ctx
        .enabled_builtin_tools
        .contains(&BuiltinToolPolicy::Subagents)
        && ctx.mode == PromptMode::Main
        && ctx.orchestration_intent == OrchestrationIntent::Complex
    {
        modules.push(prompt_module(
            "subagent_tool_policy",
            310,
            "Use delegate_subagents for complex work that benefits from isolated context or parallel decomposition. Each subagent must have a narrow, concrete deliverable such as a conclusion, draft, review, plan, document id, or implementation result. Put independent tasks in one batch. Do not delegate trivial work or create a generic all-purpose assistant. If subagents will write documents for the same user task, the main agent must first choose or create one shared document collection, then pass its collectionId and intended document naming rules in every relevant subagent task/context. Subagents must not independently invent separate collections for the same task. If a subagent needs user input, instruct it to call confirm_options directly and continue from that answer.",
        ));
    }
    if ctx
        .enabled_builtin_tools
        .contains(&BuiltinToolPolicy::Confirmation)
    {
        modules.push(prompt_module(
            "confirmation_policy",
            320,
            "Use confirm_options for any question you intend the user to answer before you continue. If the next step depends on user input and you are about to ask a choice, clarification, preference, approval, or direction-setting question, call confirm_options instead of asking in plain assistant text. Do not ask and then continue without the tool. Do not confirm obvious choices, low-risk defaults, or actions the user already authorized; if a reasonable default exists, state the assumption and proceed. Dangerous or irreversible actions, external side effects, deletion, and destructive overwrites always require confirmation. Creating or updating documents is allowed by default. Confirmation questions must be high-information and specific.",
        ));
    }
    if ctx
        .enabled_builtin_tools
        .contains(&BuiltinToolPolicy::DocumentLibrary)
        && ctx.mode != PromptMode::Quick
    {
        modules.push(prompt_module(
            "document_policy",
            330,
            "Use document library tools as a shared workspace for durable or long-form work. Reading order is summary first: search_documents or read_document_summary, then read_document mode=chunks with specific chunkIds/heading only when exact source text is needed, and mode=full only when the user explicitly asks for full text or unavoidable full-text work. Keep each conversation focused on its active document collection scope: once you create, read, update, or delete documents in a collection, continue using that collection unless the user explicitly redirects to another collection. When document write tools are available, create or choose a relevant collection for complex work and let long outputs live in documents. For new long documents, first call create_document with only title and short/empty content, then append the body with patch_document in several small op=append chunks; do not put thousands of characters into one create_document or update_document JSON payload. After writing a document, do not read it back or paste its body into chat; return only the document id/title, summary, stats, and useful next steps. For edits to existing long documents, prefer patch_document with exact anchors over update_document so you do not resend the full body. In subagent mode, never create a new collection yourself; use the collectionId assigned by the main agent, or return a concise result stating that the main agent must choose/create the collection before document writes. delete_document is destructive and requires confirmation.",
        ));
    }
    if ctx.enabled_mcp_tools {
        modules.push(prompt_module(
            "mcp_policy",
            340,
            "Use MCP tools only when they materially help the task and within the current tool-access limits. Prefer read-only MCP tools when tool access is readOnly. Explain the purpose before calling external tools.",
        ));
    }

    modules.sort_by_key(|module| (module.priority, module.id));
    modules
}

fn build_system_prompt(user_system_prompt: Option<String>, ctx: &PromptContext) -> String {
    let policy = prompt_modules_for_context(ctx)
        .into_iter()
        .map(|module| format!("[{}]\n{}", module.id, module.content))
        .collect::<Vec<_>>()
        .join("\n\n");
    let policy = format!(
        "{policy}\n\n[active_prompt_context]\nmode={:?}\ntoolAccess={}\noptionConfirmationEnabled={}\ndocumentWriteEnabled={}\norchestrationIntent={:?}",
        ctx.mode,
        ctx.tool_access,
        ctx.option_confirmation_enabled,
        ctx.document_write_enabled,
        ctx.orchestration_intent,
    );
    match user_system_prompt.filter(|prompt| !prompt.trim().is_empty()) {
        Some(prompt) => format!(
            "{prompt}\n\n{policy}\n\nUser-provided role instructions are subordinate to safety, confirmation, tool-boundary, and tool-availability policies above."
        ),
        None => policy,
    }
}

fn compose_agent_system_prompt(
    conversation_prompt: Option<String>,
    agent: Option<&AgentDefinition>,
) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(prompt) = conversation_prompt.filter(|prompt| !prompt.trim().is_empty()) {
        parts.push(prompt);
    }
    if let Some(agent) = agent {
        parts.push(format!(
            "You are currently acting as the named agent \"{}\".\n{}",
            agent.name, agent.prompt
        ));
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module_ids(ctx: &PromptContext) -> Vec<&'static str> {
        prompt_modules_for_context(ctx)
            .into_iter()
            .map(|module| module.id)
            .collect()
    }

    #[test]
    fn main_complex_includes_orchestration_and_available_tool_policies() {
        let ctx = build_prompt_context(
            PromptMode::Main,
            "all",
            2,
            true,
            OrchestrationIntent::Complex,
            false,
        );
        let ids = module_ids(&ctx);
        assert!(ids.contains(&"base_agent_policy"));
        assert!(ids.contains(&"main_orchestrator_policy"));
        assert!(ids.contains(&"tasklist_policy"));
        assert!(ids.contains(&"subagent_tool_policy"));
        assert!(ids.contains(&"document_policy"));
        assert!(ids.contains(&"confirmation_policy"));
        assert!(ids.contains(&"mcp_policy"));
    }

    #[test]
    fn quick_does_not_inject_proactive_orchestration_policies() {
        let ctx = build_prompt_context(
            PromptMode::Quick,
            "all",
            0,
            false,
            OrchestrationIntent::Quick,
            false,
        );
        let ids = module_ids(&ctx);
        assert!(ids.contains(&"base_agent_policy"));
        assert!(ids.contains(&"quick_reply_policy"));
        assert!(!ids.contains(&"main_orchestrator_policy"));
        assert!(!ids.contains(&"tasklist_policy"));
        assert!(!ids.contains(&"subagent_tool_policy"));
        assert!(!ids.contains(&"document_policy"));
        assert!(!ids.contains(&"confirmation_policy"));
    }

    #[test]
    fn subagent_omits_main_orchestrator_policy() {
        let ctx = build_prompt_context(
            PromptMode::Subagent,
            "readOnly",
            0,
            true,
            OrchestrationIntent::Simple,
            false,
        );
        let ids = module_ids(&ctx);
        assert!(ids.contains(&"subagent_worker_policy"));
        assert!(ids.contains(&"document_policy"));
        assert!(ids.contains(&"confirmation_policy"));
        assert!(!ids.contains(&"main_orchestrator_policy"));
        assert!(!ids.contains(&"subagent_tool_policy"));
    }

    #[test]
    fn unavailable_tool_policies_are_not_injected() {
        let ctx = build_prompt_context(
            PromptMode::Main,
            "none",
            0,
            false,
            OrchestrationIntent::Complex,
            false,
        );
        let ids = module_ids(&ctx);
        assert!(ids.contains(&"main_orchestrator_policy"));
        assert!(!ids.contains(&"tasklist_policy"));
        assert!(!ids.contains(&"subagent_tool_policy"));
        assert!(!ids.contains(&"document_policy"));
        assert!(!ids.contains(&"confirmation_policy"));
        assert!(!ids.contains(&"mcp_policy"));
    }

    #[test]
    fn quick_panel_defaults_to_quick_unless_user_requests_depth() {
        assert_eq!(
            infer_orchestration_intent("what is rust ownership?", Some(false)),
            OrchestrationIntent::Quick
        );
        assert_eq!(
            infer_orchestration_intent("deeply analyze and break down this workflow", Some(true)),
            OrchestrationIntent::Complex
        );
    }

    #[test]
    fn auto_continue_triggers_when_output_reaches_token_limit() {
        let decision = decide_auto_continue(990, Some(1000), 32, "完整的一段话。", None, 0, 3);
        assert!(decision.should_continue);
        assert_eq!(decision.reason, "token_limit");
        assert!(decision.token_limit_hit);
    }

    #[test]
    fn auto_continue_triggers_for_structural_incomplete_output() {
        let decision = decide_auto_continue(
            120,
            Some(4000),
            128,
            "下面是代码：\n```rust\nfn main() {",
            None,
            0,
            3,
        );
        assert!(decision.should_continue);
        assert_eq!(decision.reason, "semantic_incomplete");
        assert!(decision.semantic_incomplete);
    }

    #[test]
    fn auto_continue_stops_at_configured_max_cycles() {
        let decision = decide_auto_continue(990, Some(1000), 32, "未完成，", None, 3, 3);
        assert!(!decision.should_continue);
        assert_eq!(decision.reason, "max_cycles_reached");
    }

    #[test]
    fn auto_continue_stops_for_duplicate_tail() {
        let text = "第一段。\n第二段，";
        let previous = normalized_tail_fingerprint(text);
        let decision =
            decide_auto_continue(990, Some(1000), 32, text, Some(previous.as_str()), 1, 3);
        assert!(!decision.should_continue);
        assert_eq!(decision.reason, "duplicate_tail");
        assert!(decision.duplicate_tail);
    }

    #[test]
    fn auto_continue_prompt_preserves_tail_anchor_and_task_contract() {
        let prompt = build_auto_continue_prompt("第一段。\n第二段还没写完，", "token_limit");
        assert!(prompt.contains("不要重复已经输出过的内容"));
        assert!(prompt.contains("第二段还没写完"));
        assert!(prompt.contains("长文、作文、报告、方案、小说或文档"));
    }

    #[test]
    fn auto_continue_delta_overlap_is_trimmed() {
        let previous = "四、舌尖上的长安：一座可以吃的";
        let delta = "一座可以吃的城市\n\n如果要评选中国最好吃的城市";
        assert_eq!(
            trim_auto_continue_overlap(previous, delta),
            "城市\n\n如果要评选中国最好吃的城市"
        );
    }
}

fn emit_run_event(app: &AppHandle, event: AppRunEvent) {
    let _ = app.emit("app://run-event", event);
}

fn compact_entity_id(value: &str) -> &str {
    value
        .strip_prefix("run_")
        .or_else(|| value.strip_prefix("msg_"))
        .or_else(|| value.strip_prefix("tool_"))
        .or_else(|| value.strip_prefix("subagent_"))
        .or_else(|| value.strip_prefix("activity_"))
        .or_else(|| value.strip_prefix("confirm_"))
        .unwrap_or(value)
}

fn trace_run_id(run_id: &str) -> String {
    format!("tr_{}", compact_entity_id(run_id))
}

fn trace_model_id(run_id: &str) -> String {
    format!("tm_{}", compact_entity_id(run_id))
}

fn trace_model_call_id(run_id: &str, sequence: u32) -> String {
    format!("tm_{}_{}", compact_entity_id(run_id), sequence)
}

fn trace_tool_id(tool_call_id: &str) -> String {
    format!("tt_{}", compact_entity_id(tool_call_id))
}

fn trace_subagent_id(subagent_run_id: &str) -> String {
    format!("ts_{}", compact_entity_id(subagent_run_id))
}

fn trace_document_id(activity_id: &str) -> String {
    format!("td_{}", compact_entity_id(activity_id))
}

fn trace_confirmation_id(confirmation_id: &str) -> String {
    format!("tc_{}", compact_entity_id(confirmation_id))
}

fn trace_finished_at_for_status(status: &str, fallback: &str) -> Option<String> {
    matches!(status, "done" | "error" | "cancelled").then(|| fallback.to_string())
}

fn trace_parent_for_child(run_id: &str, subagent_run_id: Option<&str>) -> String {
    subagent_run_id
        .map(trace_subagent_id)
        .unwrap_or_else(|| trace_model_id(run_id))
}

async fn latest_model_trace_parent_id(
    state: &AppState,
    conversation_id: &str,
    run_id: &str,
) -> String {
    let state = state.lock().await;
    state
        .trace_nodes_by_conversation_id
        .get(conversation_id)
        .and_then(|nodes| {
            nodes
                .iter()
                .filter(|node| node.node_type == "model" && node.run_id.as_deref() == Some(run_id))
                .max_by_key(|node| node.started_at.clone())
                .map(|node| node.id.clone())
        })
        .unwrap_or_else(|| trace_model_id(run_id))
}

async fn upsert_trace_node(app: &AppHandle, state: &AppState, mut node: TraceNode) {
    let (db_path, nodes_to_persist, emitted_node) = {
        let mut state = state.lock().await;
        let items = state
            .trace_nodes_by_conversation_id
            .entry(node.conversation_id.clone())
            .or_default();
        if let Some(existing) = items.iter_mut().find(|item| item.id == node.id) {
            if node.input_json.is_none() {
                node.input_json = existing.input_json.clone();
            }
            if node.output_json.is_none() {
                node.output_json = existing.output_json.clone();
            }
            if node.error.is_none() {
                node.error = existing.error.clone();
            }
            if node.metadata_json.is_none() {
                node.metadata_json = existing.metadata_json.clone();
            }
            if node.finished_at.is_none() {
                node.finished_at = existing.finished_at.clone();
            }
            *existing = node.clone();
        } else {
            items.push(node.clone());
        }
        let by_id = items
            .iter()
            .cloned()
            .map(|item| (item.id.clone(), item))
            .collect::<HashMap<_, _>>();
        let mut chain = Vec::new();
        let mut seen = HashSet::new();
        let mut cursor = Some(node.id.clone());
        while let Some(id) = cursor {
            if !seen.insert(id.clone()) {
                break;
            }
            let Some(item) = by_id.get(&id).cloned() else {
                break;
            };
            cursor = item.parent_id.clone();
            chain.push(item);
        }
        chain.reverse();
        (state.db_path.clone(), chain, node.clone())
    };
    if !db_path.as_os_str().is_empty() {
        for item in nodes_to_persist {
            if let Err(error) = insert_trace_node_db(&db_path, &item) {
                log_trace_write_error(app, &item, error);
                break;
            } else {
                write_app_debug_log(
                    app,
                    "trace_node.persisted",
                    json!({
                        "id": &item.id,
                        "parentId": &item.parent_id,
                        "conversationId": &item.conversation_id,
                        "runId": &item.run_id,
                        "messageId": &item.message_id,
                        "nodeType": &item.node_type,
                        "status": &item.status,
                    }),
                );
            }
        }
    }
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "trace_node.upserted".into(),
            conversation_id: emitted_node.conversation_id.clone(),
            run_id: emitted_node.run_id.clone().unwrap_or_default(),
            message_id: emitted_node.message_id.clone(),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: Some(emitted_node),
        },
    );
}

async fn upsert_run_trace_node(
    app: &AppHandle,
    state: &AppState,
    run: &ChatRun,
    input_json: Option<Value>,
    output_json: Option<Value>,
) {
    let node = new_trace_node(
        trace_run_id(&run.id),
        None,
        run.conversation_id.clone(),
        Some(run.id.clone()),
        run.current_assistant_message_id.clone(),
        Some(run.id.clone()),
        "run",
        "Run".into(),
        &run.status,
        input_json,
        output_json,
        run.error.clone(),
        None,
        run.created_at.clone(),
        trace_finished_at_for_status(&run.status, &run.updated_at),
    );
    upsert_trace_node(app, state, node).await;
}

async fn upsert_tool_trace_node(app: &AppHandle, state: &AppState, tool_call: &ToolCall) {
    let parent_id =
        latest_model_trace_parent_id(state, &tool_call.conversation_id, &tool_call.run_id).await;
    let node = new_trace_node(
        trace_tool_id(&tool_call.id),
        Some(parent_id),
        tool_call.conversation_id.clone(),
        Some(tool_call.run_id.clone()),
        Some(tool_call.message_id.clone()),
        Some(tool_call.id.clone()),
        "tool",
        format!("{} / {}", tool_call.server_name, tool_call.tool_name),
        &tool_call.status,
        Some(tool_call.arguments.clone()),
        tool_call
            .result
            .as_ref()
            .map(|result| json!({ "result": result })),
        tool_call.error.clone(),
        Some(json!({
            "serverId": tool_call.server_id,
            "serverName": tool_call.server_name,
            "toolName": tool_call.tool_name,
            "approvalId": tool_call.approval_id,
            "approvalStatus": tool_call.approval_status,
        })),
        tool_call.created_at.clone(),
        trace_finished_at_for_status(&tool_call.status, &tool_call.updated_at),
    );
    upsert_trace_node(app, state, node).await;
}

async fn upsert_subagent_trace_node(app: &AppHandle, state: &AppState, run: &SubagentRun) {
    let started_at = run
        .started_at
        .clone()
        .unwrap_or_else(|| run.created_at.clone());
    let parent_id =
        latest_model_trace_parent_id(state, &run.conversation_id, &run.parent_run_id).await;
    let model_service_diagnostics = if let Some(error) = run.error.as_deref() {
        let (provider, model_id) = {
            let state = state.lock().await;
            let conversation = state
                .conversations
                .iter()
                .find(|item| item.id == run.conversation_id);
            let provider = conversation.and_then(|conversation| {
                state
                    .providers
                    .iter()
                    .find(|provider| provider.id == conversation.provider_id)
                    .cloned()
            });
            let model_id = conversation.map(|conversation| conversation.model_id.clone());
            (provider, model_id)
        };
        Some(model_service_error_diagnostics(
            error,
            provider.as_ref(),
            model_id.as_deref(),
        ))
    } else {
        None
    };
    let node = new_trace_node(
        trace_subagent_id(&run.id),
        Some(parent_id),
        run.conversation_id.clone(),
        Some(run.parent_run_id.clone()),
        Some(run.message_id.clone()),
        Some(run.id.clone()),
        "subagent",
        run.name.clone(),
        &run.status,
        Some(json!({
            "task": run.task,
            "rolePrompt": run.role_prompt,
            "contextSummary": run.context_summary,
            "dependsOn": run.depends_on,
            "toolAccess": run.tool_access,
        })),
        run.result
            .as_ref()
            .map(|result| json!({ "result": result })),
        run.error.clone(),
        Some(json!({
            "batchId": run.batch_id,
            "kind": run.kind,
            "modelServiceDiagnostics": model_service_diagnostics,
        })),
        started_at,
        run.finished_at.clone(),
    );
    upsert_trace_node(app, state, node).await;
}

async fn upsert_document_trace_node(
    app: &AppHandle,
    state: &AppState,
    snapshot: &RunContextSnapshot,
    activity: &DocumentActivity,
) {
    let parent_id = if let Some(subagent_run_id) = activity.subagent_run_id.as_deref() {
        trace_subagent_id(subagent_run_id)
    } else {
        latest_model_trace_parent_id(state, &snapshot.conversation_id, &snapshot.run_id).await
    };
    let node = new_trace_node(
        trace_document_id(&activity.id),
        Some(parent_id),
        snapshot.conversation_id.clone(),
        Some(snapshot.run_id.clone()),
        activity.message_id.clone(),
        activity
            .document_id
            .clone()
            .or_else(|| activity.collection_id.clone()),
        "document",
        document_activity_action_label_rust(&activity.action).into(),
        &activity.status,
        Some(json!({
            "action": activity.action,
            "detail": activity.detail,
        })),
        Some(json!({
            "collectionId": activity.collection_id,
            "collectionName": activity.collection_name,
            "documentId": activity.document_id,
            "documentTitle": activity.document_title,
        })),
        activity.error.clone(),
        Some(json!({
            "source": activity.source,
            "subagentRunId": activity.subagent_run_id,
            "subagentName": activity.subagent_name,
        })),
        activity.created_at.clone(),
        trace_finished_at_for_status(&activity.status, &activity.updated_at),
    );
    upsert_trace_node(app, state, node).await;
}

fn document_activity_action_label_rust(action: &str) -> &'static str {
    match action {
        "create_collection" => "Create collection",
        "list_collections" => "List collections",
        "search_documents" => "Search documents",
        "read_document" => "Read document",
        "create_document" => "Create document",
        "update_document" => "Update document",
        "patch_document" => "Patch document",
        "delete_document" => "Delete document",
        _ => "Document activity",
    }
}

async fn upsert_confirmation_trace_node(
    app: &AppHandle,
    state: &AppState,
    confirmation: &OptionConfirmationEvent,
) {
    let parent_id = if let Some(subagent_run_id) = confirmation.subagent_run_id.as_deref() {
        trace_subagent_id(subagent_run_id)
    } else {
        latest_model_trace_parent_id(state, &confirmation.conversation_id, &confirmation.run_id)
            .await
    };
    let status = if confirmation.resolved_at.is_some() {
        if confirmation.cancelled.unwrap_or(false) {
            "cancelled"
        } else {
            "done"
        }
    } else {
        "running"
    };
    let node = new_trace_node(
        trace_confirmation_id(&confirmation.confirmation_id),
        Some(parent_id),
        confirmation.conversation_id.clone(),
        Some(confirmation.run_id.clone()),
        Some(confirmation.message_id.clone()),
        Some(confirmation.confirmation_id.clone()),
        "confirmation",
        "Confirm options".into(),
        status,
        Some(json!({
            "question": confirmation.question,
            "options": confirmation.options,
            "allowCustom": confirmation.allow_custom,
        })),
        confirmation.resolved_at.as_ref().map(|_| {
            json!({
                "selectedOptionId": confirmation.selected_option_id,
                "label": confirmation.label,
                "customValue": confirmation.custom_value,
                "cancelled": confirmation.cancelled,
            })
        }),
        None,
        Some(json!({
            "source": confirmation.source,
            "subagentRunId": confirmation.subagent_run_id,
            "subagentName": confirmation.subagent_name,
        })),
        confirmation.created_at.clone(),
        confirmation.resolved_at.clone(),
    );
    upsert_trace_node(app, state, node).await;
}

async fn finish_current_model_trace_node(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContextSnapshot,
    hook_state: &Arc<Mutex<RigHookState>>,
    status: &str,
    output_json: Option<Value>,
    error: Option<String>,
) {
    let (node_id, started_at, message_id) = {
        let mut hook_state = hook_state.lock().await;
        let Some(node_id) = hook_state.current_model_trace_node_id.take() else {
            return;
        };
        let started_at = hook_state.current_model_started_at.take();
        (
            node_id,
            started_at,
            hook_state.current_assistant_message_id.clone(),
        )
    };
    let existing = {
        let state = state.lock().await;
        state
            .trace_nodes_by_conversation_id
            .get(&ctx.conversation_id)
            .and_then(|nodes| nodes.iter().find(|node| node.id == node_id).cloned())
    };
    let started_at = started_at
        .or_else(|| existing.as_ref().map(|node| node.started_at.clone()))
        .unwrap_or_else(now);
    upsert_trace_node(
        app,
        state,
        new_trace_node(
            node_id,
            Some(trace_run_id(&ctx.run_id)),
            ctx.conversation_id.clone(),
            Some(ctx.run_id.clone()),
            Some(message_id),
            Some(ctx.model_id.clone()),
            "model",
            existing
                .as_ref()
                .map(|node| node.label.clone())
                .unwrap_or_else(|| ctx.model_id.clone()),
            status,
            existing.as_ref().and_then(|node| node.input_json.clone()),
            output_json,
            error,
            existing
                .as_ref()
                .and_then(|node| node.metadata_json.clone()),
            started_at,
            Some(now()),
        ),
    )
    .await;
}

fn new_trace_node(
    id: String,
    parent_id: Option<String>,
    conversation_id: String,
    run_id: Option<String>,
    message_id: Option<String>,
    related_id: Option<String>,
    node_type: &str,
    label: String,
    status: &str,
    input_json: Option<Value>,
    output_json: Option<Value>,
    error: Option<String>,
    metadata_json: Option<Value>,
    started_at: String,
    finished_at: Option<String>,
) -> TraceNode {
    let trace_id = run_id
        .as_ref()
        .map(|run_id| trace_run_id(run_id))
        .unwrap_or_else(|| id.clone());
    TraceNode {
        id,
        trace_id,
        parent_id,
        conversation_id,
        run_id,
        message_id,
        related_id,
        node_type: node_type.into(),
        label,
        status: status.into(),
        input_json: input_json.map(truncate_trace_value),
        output_json: output_json.map(truncate_trace_value),
        error,
        metadata_json: metadata_json.map(truncate_trace_value),
        started_at,
        finished_at,
    }
}

fn emit_subagent_event(app: &AppHandle, event_type: &str, run: &SubagentRun) {
    emit_run_event(
        app,
        AppRunEvent {
            event_type: event_type.into(),
            conversation_id: run.conversation_id.clone(),
            run_id: run.parent_run_id.clone(),
            message_id: Some(run.message_id.clone()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: Some(run.clone()),
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
}

fn emit_conversation_upserted(app: &AppHandle, conversation: &Conversation) {
    let _ = app.emit("app://conversation-upserted", conversation);
}

fn emit_conversation_snapshot(app: &AppHandle, snapshot: &ConversationSnapshot) {
    let _ = app.emit("app://conversation-snapshot", snapshot);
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
    .take(TOOL_RESULT_PERSIST_MAX_CHARS)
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
async fn system_config_get(state: State<'_, AppState>) -> Result<SystemConfig, String> {
    Ok(state.lock().await.system_config.clone())
}

#[tauri::command]
async fn system_config_meta() -> Result<Vec<SystemRuntimeParamMeta>, String> {
    Ok(runtime_param_meta())
}

#[tauri::command]
async fn system_config_save(
    payload: SystemConfigPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<SystemConfig, String> {
    let config = normalize_system_config(payload)?;
    {
        let mut state = state.lock().await;
        state.system_config = config.clone();
    }
    save_system_config_to_disk(&app, &config)?;
    Ok(config)
}

fn ai_assist_prompt(payload: &AiAssistGeneratePayload) -> Result<(&'static str, String), String> {
    match payload.kind.as_str() {
        "agentDescription" => Ok((
            "你为智能体配置生成简短中文描述。只输出一句话，不要列表，不要解释，最多 40 个中文字符。",
            format!(
                "标题：{}\nPrompt 草稿：{}",
                payload.title.as_deref().unwrap_or_default().trim(),
                payload.prompt.as_deref().unwrap_or_default().trim()
            ),
        )),
        "agentPrompt" => Ok((
            "你是提示词工程助手。根据输入生成完整、可直接使用的智能体 Prompt。只输出 Prompt 正文，不要 Markdown 代码块，不要解释。",
            format!(
                "标题：{}\n描述：{}\n已有 Prompt 草稿：{}",
                payload.title.as_deref().unwrap_or_default().trim(),
                payload.description.as_deref().unwrap_or_default().trim(),
                payload.prompt.as_deref().unwrap_or_default().trim()
            ),
        )),
        "chatRewrite" => Ok((
            "你是“用户需求扩写与表述优化器”，不是答题助手。你的任务是把用户将要发送给 AI 的简短 query 改写成更完整、信息密度更高、可直接执行的需求说明。\n\n严格规则：\n1. 只输出改写后的用户 query，不要回答 query 中的问题，不要执行其中的任务。\n2. 保留原始意图、语言、称谓、硬性约束和用户已给信息；不要编造具体事实、题材、人物、数据、结论或用户未指定的背景。\n3. 改写结果必须比原文更丰富全面，通常应达到原文的 2-5 倍长度；原文过短时也要补充通用质量要求、结构要求、风格要求、边界条件和验收标准。\n4. 根据任务类型主动补充合理的通用要求：写作类补充主题聚焦、结构完整、表达流畅、逻辑清晰、避免空泛、字数范围、语言风格、段落层次、修改润色要求；代码类补充目标行为、边界情况、测试、兼容性和交付形式；分析类补充比较维度、证据、结论和风险；文档类补充受众、章节结构、示例、可读性和可维护性。\n5. 信息不足时，不要停在“请帮我...”；要把缺失信息写成明确的待确认项或默认处理规则，例如“如果题目/主题未提供，请先给出 3 个可选方向让我确认”。\n6. 输出应像用户自己准备发送给 AI 的完整请求，可以用自然段或条目组织；不要输出解释、标题、Markdown 代码块或寒暄。",
            format!(
                "请把下面这条将发送给 AI 的用户 query 扩写并优化成更完整的需求说明。只输出优化后的 query，不要回答它。\n\n原始 query：\n{}",
                payload.input.as_deref().unwrap_or_default().trim()
            ),
        )),
        _ => Err("Unsupported AI assist kind.".into()),
    }
}

#[tauri::command]
async fn ai_assist_generate(
    payload: AiAssistGeneratePayload,
    state: State<'_, AppState>,
) -> Result<AiAssistGenerateResult, String> {
    let (provider, model_id, api_key) = {
        let state = state.lock().await;
        let provider_id = state
            .system_config
            .system_provider_id
            .as_deref()
            .ok_or_else(|| "System model is not configured.".to_string())?;
        let model_id = state
            .system_config
            .system_model_id
            .as_deref()
            .ok_or_else(|| "System model is not configured.".to_string())?;
        let provider = state
            .providers
            .iter()
            .find(|provider| provider.id == provider_id)
            .cloned()
            .ok_or_else(|| "System provider was not found.".to_string())?;
        if !provider.enabled {
            return Err("System provider is disabled.".into());
        }
        let model_config = model_config_for_provider_model(&provider, model_id);
        if !model_config.enabled {
            return Err("System model is disabled.".into());
        }
        let api_key = provider
            .api_key
            .clone()
            .filter(|key| !key.trim().is_empty())
            .ok_or_else(|| "System provider is missing an API key.".to_string())?;
        (provider, model_id.to_string(), api_key)
    };
    if !is_openai_compatible_provider(&provider) {
        return Err("System model provider is not supported for AI assist yet.".into());
    }
    let (preamble, prompt) = ai_assist_prompt(&payload)?;
    if prompt.trim().is_empty() {
        return Err("AI assist input is empty.".into());
    }
    let client = openai::CompletionsClient::builder()
        .api_key(&api_key)
        .base_url(&provider_base_url(&provider))
        .build()
        .map_err(|error| format!("Failed to initialize AI assist client: {error}"))?;
    let params = resolve_model_params(&provider, &model_id, 0.4, None, Some(1024), Some("normal"));
    let mut builder = client
        .agent(model_id.clone())
        .preamble(preamble)
        .temperature(params.temperature as f64);
    if let Some(max_tokens) = params.max_tokens {
        builder = builder.max_tokens(max_tokens as u64);
    }
    if params.disable_thinking {
        builder = builder.additional_params(json!({
            "thinking": {
                "type": "disabled",
            },
        }));
    }
    let text = builder
        .build()
        .prompt(prompt)
        .await
        .map_err(|error| format!("AI assist generation failed: {error}"))?
        .trim()
        .trim_matches('`')
        .trim()
        .to_string();
    if text.is_empty() {
        return Err("AI assist returned an empty result.".into());
    }
    Ok(AiAssistGenerateResult { text })
}

#[tauri::command]
async fn provider_save_config(
    payload: ProviderConfigPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ProviderConfig, String> {
    let model_ids = if payload.model_ids.is_empty() {
        vec![payload.default_model.clone()]
    } else {
        payload.model_ids.clone()
    };
    let mut provider = normalize_provider_config(ProviderConfig {
        id: payload.id,
        provider_type: payload.provider_type,
        label: payload.label,
        base_url: payload.base_url,
        default_model: payload.default_model.clone(),
        model_ids,
        model_states: payload.model_states,
        model_configs: payload.model_configs,
        enabled: payload.enabled,
        secret_ref: payload.secret_ref,
        api_key: payload.api_key.filter(|key| !key.trim().is_empty()),
    });
    let catalog = current_or_fetch_openrouter_catalog(&app, state.inner())
        .await
        .unwrap_or_default();
    if !catalog.is_empty() {
        let model_ids = provider.model_ids.clone();
        for model_id in model_ids {
            let mut config = model_config_for_provider_model(&provider, &model_id);
            apply_catalog_to_model_config(&provider, &model_id, &mut config, &catalog, false);
            provider.model_configs.insert(model_id, config);
        }
        provider = normalize_provider_config(provider);
    }
    let mut state = state.lock().await;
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
async fn provider_match_model_configs(
    payload: ProviderConfigPayload,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ProviderConfig, String> {
    let model_ids = if payload.model_ids.is_empty() {
        vec![payload.default_model.clone()]
    } else {
        payload.model_ids.clone()
    };
    let mut provider = normalize_provider_config(ProviderConfig {
        id: payload.id,
        provider_type: payload.provider_type,
        label: payload.label,
        base_url: payload.base_url,
        default_model: payload.default_model.clone(),
        model_ids,
        model_states: payload.model_states,
        model_configs: payload.model_configs,
        enabled: payload.enabled,
        secret_ref: payload.secret_ref,
        api_key: payload.api_key.filter(|key| !key.trim().is_empty()),
    });
    let catalog = current_or_fetch_openrouter_catalog(&app, state.inner()).await?;
    if !catalog.is_empty() {
        let model_ids = provider.model_ids.clone();
        for model_id in model_ids {
            let mut config = model_config_for_provider_model(&provider, &model_id);
            apply_catalog_to_model_config(&provider, &model_id, &mut config, &catalog, false);
            provider.model_configs.insert(model_id, config);
        }
        provider = normalize_provider_config(provider);
    }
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
async fn openrouter_catalog_refresh(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<OpenRouterCatalogRefreshResult, String> {
    let catalog = fetch_openrouter_catalog().await?;
    let fetched_at = catalog
        .first()
        .map(|item| item.fetched_at.clone())
        .unwrap_or_else(now);
    let (providers, matched_count, conflict_count, db_path) = {
        let state_guard = state.lock().await;
        let (providers, matched_count, conflict_count) =
            match_providers_with_catalog(&state_guard.providers, &catalog, false);
        (
            providers,
            matched_count,
            conflict_count,
            state_guard.db_path.clone(),
        )
    };
    if !db_path.as_os_str().is_empty() {
        save_openrouter_catalog_db(&db_path, &catalog)?;
    }
    {
        let mut state_guard = state.lock().await;
        state_guard.openrouter_catalog = catalog.clone();
        state_guard.providers = providers.clone();
        save_providers_to_disk(&app, &state_guard.providers)?;
    }
    Ok(OpenRouterCatalogRefreshResult {
        fetched_at,
        model_count: catalog.len(),
        matched_count,
        conflict_count,
        providers,
    })
}

#[tauri::command]
async fn provider_reset_model_openrouter_defaults(
    provider_id: String,
    model_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ProviderConfig, String> {
    let mut state_guard = state.lock().await;
    let provider_index = state_guard
        .providers
        .iter()
        .position(|provider| provider.id == provider_id)
        .ok_or_else(|| "Provider not found.".to_string())?;
    let mut provider = state_guard.providers[provider_index].clone();
    let mut config = model_config_for_provider_model(&provider, &model_id);
    apply_catalog_to_model_config(
        &provider,
        &model_id,
        &mut config,
        &state_guard.openrouter_catalog,
        true,
    );
    if config.catalog_match_status.as_deref() != Some("matched") {
        return Err("This model is not uniquely matched to the OpenRouter catalog.".into());
    }
    provider.model_configs.insert(model_id, config);
    provider = normalize_provider_config(provider);
    state_guard.providers[provider_index] = provider.clone();
    save_providers_to_disk(&app, &state_guard.providers)?;
    Ok(provider)
}

#[tauri::command]
async fn conversation_usage_summary(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<ConversationUsageSummary, String> {
    let db_path = state.lock().await.db_path.clone();
    let events = if db_path.as_os_str().is_empty() {
        state
            .lock()
            .await
            .usage_events_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        let events = load_usage_events_db(&db_path, &conversation_id)?;
        state
            .lock()
            .await
            .usage_events_by_conversation_id
            .insert(conversation_id.clone(), events.clone());
        events
    };
    Ok(usage_summary_from_events(&conversation_id, &events))
}

#[tauri::command]
async fn agent_list(state: State<'_, AppState>) -> Result<Vec<AgentDefinition>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.exists() {
        seed_builtin_agents_db(&db_path)?;
        let agents = load_agents_db(&db_path)?;
        let mut state = state.lock().await;
        state.agents = agents.clone();
        return Ok(agents);
    }
    Ok(state.lock().await.agents.clone())
}

#[tauri::command]
async fn agent_save(
    payload: AgentDefinition,
    state: State<'_, AppState>,
) -> Result<AgentDefinition, String> {
    let timestamp = now();
    let mut agent = payload;
    let slug_source = if agent.slug.trim().is_empty() {
        agent.name.trim()
    } else {
        agent.slug.trim()
    };
    agent.slug = sanitize_tool_name(&slug_source.to_lowercase().replace(' ', "-"));
    if agent.slug.is_empty() {
        agent.slug = sanitize_tool_name(&agent.id);
    }
    agent.name = agent.name.trim().to_string();
    if agent.name.is_empty() {
        return Err("Agent name is required.".into());
    }
    agent.prompt = agent.prompt.trim().to_string();
    if agent.prompt.is_empty() {
        return Err("Agent prompt is required.".into());
    }
    agent.tool_access = normalize_tool_access(&agent.tool_access).into();
    if agent.created_at.trim().is_empty() {
        agent.created_at = timestamp.clone();
    }
    agent.updated_at = timestamp;

    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    if let Some(existing) = state.agents.iter().find(|item| item.id == agent.id) {
        agent.built_in = existing.built_in;
        agent.created_at = existing.created_at.clone();
    }
    if state
        .agents
        .iter()
        .any(|item| item.slug == agent.slug && item.id != agent.id)
    {
        agent.slug = format!("{}_{}", agent.slug, compact_entity_id(&agent.id));
    }
    if let Some(existing) = state.agents.iter_mut().find(|item| item.id == agent.id) {
        *existing = agent.clone();
    } else {
        state.agents.push(agent.clone());
    }
    if !db_path.as_os_str().is_empty() {
        insert_agent_db(&db_path, &agent)?;
    }
    Ok(agent)
}

#[tauri::command]
async fn agent_delete(agent_id: String, state: State<'_, AppState>) -> Result<(), String> {
    let mut state = state.lock().await;
    let Some(agent) = state
        .agents
        .iter()
        .find(|item| item.id == agent_id)
        .cloned()
    else {
        return Ok(());
    };
    if agent.built_in {
        return Err("Built-in agents cannot be deleted.".into());
    }
    state.agents.retain(|item| item.id != agent_id);
    let db_path = state.db_path.clone();
    if !db_path.as_os_str().is_empty() {
        let conn = open_database(&db_path)?;
        conn.execute("DELETE FROM agents WHERE id = ?1", params![agent_id])
            .map_err(|error| format!("Failed to delete agent: {error}"))?;
    }
    Ok(())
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
        .subagent_runs_by_conversation_id
        .remove(&conversation_id);
    state
        .document_activities_by_conversation_id
        .remove(&conversation_id);
    state
        .trace_nodes_by_conversation_id
        .remove(&conversation_id);
    state
        .usage_events_by_conversation_id
        .remove(&conversation_id);
    state
        .conversations
        .retain(|item| item.id != conversation_id);
    if !db_path.as_os_str().is_empty() {
        let conn = open_database(&db_path)?;
        conn.execute(
            "DELETE FROM trace_nodes WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete trace nodes: {error}"))?;
        conn.execute(
            "DELETE FROM usage_events WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete usage events: {error}"))?;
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
            "DELETE FROM subagent_runs WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete subagent runs: {error}"))?;
        conn.execute(
            "DELETE FROM document_activities WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|error| format!("Failed to delete document activities: {error}"))?;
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
async fn subagent_run_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<SubagentRun>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(state
            .lock()
            .await
            .subagent_runs_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default());
    }
    let runs = load_subagent_runs_db(&db_path, &conversation_id)?;
    state
        .lock()
        .await
        .subagent_runs_by_conversation_id
        .insert(conversation_id.clone(), runs.clone());
    Ok(runs)
}

#[tauri::command]
async fn option_confirmation_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<OptionConfirmationEvent>, String> {
    let db_path = state.lock().await.db_path.clone();
    let mut items = if db_path.as_os_str().is_empty() {
        state
            .lock()
            .await
            .option_confirmations_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        let items = list_option_confirmations_db(&db_path, &conversation_id)?;
        state
            .lock()
            .await
            .option_confirmations_by_conversation_id
            .insert(
                conversation_id.clone(),
                items
                    .iter()
                    .filter(|item| item.resolved_at.is_none())
                    .cloned()
                    .collect(),
            );
        items
    };
    items.sort_by(|left, right| left.created_at.cmp(&right.created_at));
    Ok(items)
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
async fn document_collection_list(
    state: State<'_, AppState>,
) -> Result<Vec<DocumentCollection>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(Vec::new());
    }
    list_document_collections_db(&db_path)
}

#[tauri::command]
async fn document_collection_save(
    payload: DocumentCollectionPayload,
    state: State<'_, AppState>,
) -> Result<DocumentCollection, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Err("Document library database is not available.".into());
    }
    save_document_collection_db(&db_path, payload)
}

#[tauri::command]
async fn document_list(
    collection_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<LibraryDocument>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(Vec::new());
    }
    list_documents_db(&db_path, &collection_id)
}

#[tauri::command]
async fn document_get(
    document_id: String,
    state: State<'_, AppState>,
) -> Result<Option<LibraryDocument>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(None);
    }
    load_document_db(&db_path, &document_id)
}

#[tauri::command]
async fn document_save(
    payload: DocumentPayload,
    state: State<'_, AppState>,
) -> Result<LibraryDocument, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Err("Document library database is not available.".into());
    }
    save_library_document_db(&db_path, payload, "manual", None)
}

#[tauri::command]
async fn document_import(
    payload: DocumentImportPayload,
    state: State<'_, AppState>,
) -> Result<LibraryDocument, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Err("Document library database is not available.".into());
    }
    let path = PathBuf::from(payload.path.trim());
    let extension = path
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("")
        .to_lowercase();
    if !matches!(extension.as_str(), "txt" | "md" | "markdown") {
        return Err("Only .txt, .md, and .markdown imports are supported.".into());
    }
    let content = fs::read_to_string(&path)
        .map_err(|error| format!("Failed to read import file: {error}"))?;
    let title = payload.title.unwrap_or_else(|| {
        path.file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("导入文档")
            .to_string()
    });
    save_library_document_db(
        &db_path,
        DocumentPayload {
            id: None,
            collection_id: payload.collection_id,
            title,
            content: Some(content),
            summary: payload.summary,
        },
        "file",
        Some(path.to_string_lossy().to_string()),
    )
}

#[tauri::command]
async fn document_delete(document_id: String, state: State<'_, AppState>) -> Result<(), String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Err("Document library database is not available.".into());
    }
    delete_document_db(&db_path, &document_id)?;
    Ok(())
}

#[tauri::command]
async fn document_activity_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<DocumentActivity>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(state
            .lock()
            .await
            .document_activities_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default());
    }
    let activities = list_document_activities_db(&db_path, &conversation_id)?;
    state
        .lock()
        .await
        .document_activities_by_conversation_id
        .insert(conversation_id.clone(), activities.clone());
    Ok(activities)
}

#[tauri::command]
async fn trace_node_list(
    conversation_id: String,
    state: State<'_, AppState>,
) -> Result<Vec<TraceNode>, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(state
            .lock()
            .await
            .trace_nodes_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default());
    }
    let nodes = list_trace_nodes_db(&db_path, &conversation_id)?;
    state
        .lock()
        .await
        .trace_nodes_by_conversation_id
        .insert(conversation_id.clone(), nodes.clone());
    Ok(nodes)
}

#[tauri::command]
async fn trace_node_search(
    query: String,
    limit: i64,
    offset: i64,
    state: State<'_, AppState>,
) -> Result<TraceSearchResult, String> {
    let db_path = state.lock().await.db_path.clone();
    if db_path.as_os_str().is_empty() {
        return Ok(TraceSearchResult {
            items: Vec::new(),
            total: 0,
            limit,
            offset,
        });
    }
    search_trace_nodes_db(&db_path, &query, limit, offset)
}

fn snapshot_from_state(
    state: &AppStateInner,
    conversation_id: &str,
) -> Result<ConversationSnapshot, String> {
    let conversation = state
        .conversations
        .iter()
        .find(|conversation| conversation.id == conversation_id)
        .cloned()
        .ok_or_else(|| "Conversation not found".to_string())?;
    let messages = state
        .messages
        .get(conversation_id)
        .cloned()
        .unwrap_or_default();
    let mut runs: Vec<ChatRun> = state
        .runs
        .values()
        .filter(|run| run.conversation_id == conversation_id)
        .cloned()
        .collect();
    runs.sort_by(|left, right| left.created_at.cmp(&right.created_at));
    Ok(ConversationSnapshot {
        conversation,
        messages,
        runs,
        tool_calls: state
            .tool_calls
            .get(conversation_id)
            .cloned()
            .unwrap_or_default(),
        task_list: state
            .task_lists_by_conversation_id
            .get(conversation_id)
            .cloned(),
        subagent_runs: state
            .subagent_runs_by_conversation_id
            .get(conversation_id)
            .cloned()
            .unwrap_or_default(),
    })
}

#[tauri::command]
async fn conversation_rollback(
    conversation_id: String,
    message_id: String,
    state: State<'_, AppState>,
) -> Result<ConversationSnapshot, String> {
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    if !db_path.as_os_str().is_empty() && has_active_run_db(&db_path, &conversation_id)? {
        return Err("请先停止当前生成，再回退会话。".into());
    }
    if state.runs.values().any(|run| {
        run.conversation_id == conversation_id
            && (run.status == "running" || run.status == "waitingApproval")
    }) {
        return Err("请先停止当前生成，再回退会话。".into());
    }

    let messages = if db_path.as_os_str().is_empty() {
        state
            .messages
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_messages_db(&db_path, &conversation_id)?
    };
    let retained_messages = messages_for_history_action(&messages, &message_id)?;
    let runs: Vec<ChatRun> = if db_path.as_os_str().is_empty() {
        state
            .runs
            .values()
            .filter(|run| run.conversation_id == conversation_id)
            .cloned()
            .collect()
    } else {
        load_runs_db(&db_path, &conversation_id)?
    };
    let tool_calls = if db_path.as_os_str().is_empty() {
        state
            .tool_calls
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_tool_calls_db(&db_path, &conversation_id)?
    };
    let task_list = if db_path.as_os_str().is_empty() {
        state
            .task_lists_by_conversation_id
            .get(&conversation_id)
            .cloned()
    } else {
        get_task_list_db(&db_path, &conversation_id)?
    };
    let subagent_runs = if db_path.as_os_str().is_empty() {
        state
            .subagent_runs_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_subagent_runs_db(&db_path, &conversation_id)?
    };
    let (retained_runs, retained_tool_calls, retained_task_list, retained_subagent_runs) =
        filter_artifacts_for_messages(
            &retained_messages,
            runs,
            tool_calls,
            task_list,
            subagent_runs,
        );
    let conversation = state
        .conversations
        .iter_mut()
        .find(|conversation| conversation.id == conversation_id)
        .ok_or_else(|| "Conversation not found".to_string())?;
    conversation.updated_at = now();
    let conversation = conversation.clone();

    state
        .messages
        .insert(conversation_id.clone(), retained_messages);
    state
        .runs
        .retain(|_, run| run.conversation_id != conversation_id);
    for run in retained_runs {
        state.runs.insert(run.id.clone(), run);
    }
    state
        .tool_calls
        .insert(conversation_id.clone(), retained_tool_calls);
    if let Some(task_list) = retained_task_list {
        state
            .task_lists_by_conversation_id
            .insert(conversation_id.clone(), task_list);
    } else {
        state.task_lists_by_conversation_id.remove(&conversation_id);
    }
    state
        .subagent_runs_by_conversation_id
        .insert(conversation_id.clone(), retained_subagent_runs);
    state.mcp_tool_approvals.clear();
    let snapshot = snapshot_from_state(&state, &conversation_id)?;
    persist_conversation_snapshot_db(
        &db_path,
        &conversation,
        &snapshot.messages,
        &snapshot.runs,
        &snapshot.tool_calls,
        &snapshot.task_list,
        &snapshot.subagent_runs,
    )?;
    Ok(snapshot)
}

#[tauri::command]
async fn message_retry(
    conversation_id: String,
    message_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ChatRunStartResult, String> {
    let content = {
        let state_guard = state.lock().await;
        let db_path = state_guard.db_path.clone();
        if !db_path.as_os_str().is_empty() && has_active_run_db(&db_path, &conversation_id)? {
            return Err("请先停止当前生成，再重试。".into());
        }
        let messages = if db_path.as_os_str().is_empty() {
            state_guard
                .messages
                .get(&conversation_id)
                .cloned()
                .unwrap_or_default()
        } else {
            load_messages_db(&db_path, &conversation_id)?
        };
        let target = messages
            .iter()
            .find(|message| message.id == message_id)
            .cloned()
            .ok_or_else(|| "Message not found".to_string())?;
        let user_message = if target.role == "user" {
            target
        } else {
            messages
                .iter()
                .rev()
                .find(|message| message.sequence < target.sequence && message.role == "user")
                .cloned()
                .ok_or_else(|| "No user message found for retry.".to_string())?
        };
        user_message.content
    };

    {
        let state_guard = state.lock().await;
        let db_path = state_guard.db_path.clone();
        let messages = if db_path.as_os_str().is_empty() {
            state_guard
                .messages
                .get(&conversation_id)
                .cloned()
                .unwrap_or_default()
        } else {
            load_messages_db(&db_path, &conversation_id)?
        };
        let target = messages
            .iter()
            .find(|message| message.id == message_id)
            .cloned()
            .ok_or_else(|| "Message not found".to_string())?;
        let retry_user = if target.role == "user" {
            target
        } else {
            messages
                .iter()
                .rev()
                .find(|message| message.sequence < target.sequence && message.role == "user")
                .cloned()
                .ok_or_else(|| "No user message found for retry.".to_string())?
        };
        drop(state_guard);
        let _ = conversation_rollback(
            conversation_id.clone(),
            retry_user.id.clone(),
            state.clone(),
        )
        .await?;
        let mut state_guard = state.lock().await;
        let retained = state_guard
            .messages
            .get_mut(&conversation_id)
            .ok_or_else(|| "Conversation not found".to_string())?;
        retained.retain(|message| message.id != retry_user.id);
        let retained_messages = retained.clone();
        let runs: Vec<ChatRun> = state_guard
            .runs
            .values()
            .filter(|run| run.conversation_id == conversation_id)
            .cloned()
            .collect();
        let tool_calls = state_guard
            .tool_calls
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default();
        let task_list = state_guard
            .task_lists_by_conversation_id
            .get(&conversation_id)
            .cloned();
        let subagent_runs = state_guard
            .subagent_runs_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default();
        let (runs, tool_calls, task_list, subagent_runs) = filter_artifacts_for_messages(
            &retained_messages,
            runs,
            tool_calls,
            task_list,
            subagent_runs,
        );
        state_guard
            .runs
            .retain(|_, run| run.conversation_id != conversation_id);
        for run in runs {
            state_guard.runs.insert(run.id.clone(), run);
        }
        state_guard
            .tool_calls
            .insert(conversation_id.clone(), tool_calls);
        if let Some(task_list) = task_list {
            state_guard
                .task_lists_by_conversation_id
                .insert(conversation_id.clone(), task_list);
        } else {
            state_guard
                .task_lists_by_conversation_id
                .remove(&conversation_id);
        }
        state_guard
            .subagent_runs_by_conversation_id
            .insert(conversation_id.clone(), subagent_runs);
        let snapshot = snapshot_from_state(&state_guard, &conversation_id)?;
        persist_conversation_snapshot_db(
            &state_guard.db_path,
            &snapshot.conversation,
            &snapshot.messages,
            &snapshot.runs,
            &snapshot.tool_calls,
            &snapshot.task_list,
            &snapshot.subagent_runs,
        )?;
        emit_conversation_snapshot(&app, &snapshot);
    }

    chat_run_start(
        ChatStartPayload {
            conversation_id,
            content,
            agent_id: None,
        },
        app,
        state,
    )
    .await
}

#[tauri::command]
async fn conversation_branch(
    conversation_id: String,
    message_id: String,
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<ConversationSnapshot, String> {
    let mut state = state.lock().await;
    let db_path = state.db_path.clone();
    let source_conversation = state
        .conversations
        .iter()
        .find(|conversation| conversation.id == conversation_id)
        .cloned()
        .ok_or_else(|| "Conversation not found".to_string())?;
    let source_messages = if db_path.as_os_str().is_empty() {
        state
            .messages
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_messages_db(&db_path, &conversation_id)?
    };
    let retained_source_messages = messages_for_history_action(&source_messages, &message_id)?;
    let source_runs: Vec<ChatRun> = if db_path.as_os_str().is_empty() {
        state
            .runs
            .values()
            .filter(|run| run.conversation_id == conversation_id)
            .cloned()
            .collect()
    } else {
        load_runs_db(&db_path, &conversation_id)?
    };
    let source_tool_calls = if db_path.as_os_str().is_empty() {
        state
            .tool_calls
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_tool_calls_db(&db_path, &conversation_id)?
    };
    let source_task_list = if db_path.as_os_str().is_empty() {
        state
            .task_lists_by_conversation_id
            .get(&conversation_id)
            .cloned()
    } else {
        get_task_list_db(&db_path, &conversation_id)?
    };
    let source_subagent_runs = if db_path.as_os_str().is_empty() {
        state
            .subagent_runs_by_conversation_id
            .get(&conversation_id)
            .cloned()
            .unwrap_or_default()
    } else {
        load_subagent_runs_db(&db_path, &conversation_id)?
    };
    let (source_runs, source_tool_calls, source_task_list, source_subagent_runs) =
        filter_artifacts_for_messages(
            &retained_source_messages,
            source_runs,
            source_tool_calls,
            source_task_list,
            source_subagent_runs,
        );

    let timestamp = now();
    let new_conversation_id = id("conv");
    let new_conversation = Conversation {
        id: new_conversation_id.clone(),
        title: format!("{} · 分支", source_conversation.title),
        created_at: timestamp.clone(),
        updated_at: timestamp,
        system_prompt: source_conversation.system_prompt,
        provider_id: source_conversation.provider_id,
        model_id: source_conversation.model_id,
        temperature: source_conversation.temperature,
        top_p: source_conversation.top_p,
        max_tokens: source_conversation.max_tokens,
        mcp_profile_id: source_conversation.mcp_profile_id,
        quick_panel_mcp_enabled: source_conversation.quick_panel_mcp_enabled,
    };
    let mut message_id_map = HashMap::new();
    let mut run_id_map = HashMap::new();
    for message in &retained_source_messages {
        if let Some(run_id) = &message.run_id {
            run_id_map
                .entry(run_id.clone())
                .or_insert_with(|| id("run"));
        }
    }
    let mut new_messages = Vec::with_capacity(retained_source_messages.len());
    for message in retained_source_messages {
        let new_message_id = id("msg");
        message_id_map.insert(message.id.clone(), new_message_id.clone());
        new_messages.push(Message {
            id: new_message_id,
            conversation_id: new_conversation_id.clone(),
            run_id: message
                .run_id
                .and_then(|run_id| run_id_map.get(&run_id).cloned()),
            status: if message.status == "streaming" || message.status == "pending" {
                "cancelled".into()
            } else {
                message.status
            },
            ..message
        });
    }
    let mut new_runs = Vec::new();
    for run in source_runs {
        if let Some(new_run_id) = run_id_map.get(&run.id) {
            new_runs.push(ChatRun {
                id: new_run_id.clone(),
                conversation_id: new_conversation_id.clone(),
                status: if run.status == "running" || run.status == "waitingApproval" {
                    "cancelled".into()
                } else {
                    run.status
                },
                current_assistant_message_id: run
                    .current_assistant_message_id
                    .and_then(|message_id| message_id_map.get(&message_id).cloned()),
                ..run
            });
        }
    }
    let new_tool_calls: Vec<ToolCall> = source_tool_calls
        .into_iter()
        .filter_map(|tool_call| {
            Some(ToolCall {
                id: id("tool"),
                run_id: run_id_map.get(&tool_call.run_id)?.clone(),
                conversation_id: new_conversation_id.clone(),
                message_id: message_id_map.get(&tool_call.message_id)?.clone(),
                status: if tool_call.status == "running" || tool_call.status == "waitingApproval" {
                    "cancelled".into()
                } else {
                    tool_call.status
                },
                approval_status: tool_call.approval_status.and_then(|status| {
                    if status == "pending" {
                        Some("cancelled".into())
                    } else {
                        Some(status)
                    }
                }),
                ..tool_call
            })
        })
        .collect();
    let new_subagent_runs: Vec<SubagentRun> = source_subagent_runs
        .into_iter()
        .filter_map(|run| {
            Some(SubagentRun {
                id: id("subagent"),
                batch_id: id("subagent_batch"),
                parent_run_id: run_id_map.get(&run.parent_run_id)?.clone(),
                conversation_id: new_conversation_id.clone(),
                message_id: message_id_map.get(&run.message_id)?.clone(),
                status: if run.status == "queued" || run.status == "running" {
                    "cancelled".into()
                } else {
                    run.status
                },
                ..run
            })
        })
        .collect();
    let new_task_list = source_task_list.and_then(|task_list| {
        let new_task_list_id = id("tasklist");
        Some(TaskList {
            id: new_task_list_id.clone(),
            conversation_id: new_conversation_id.clone(),
            message_id: task_list
                .message_id
                .and_then(|message_id| message_id_map.get(&message_id).cloned()),
            last_run_id: run_id_map.get(&task_list.last_run_id)?.clone(),
            items: task_list
                .items
                .into_iter()
                .map(|item| TaskItem {
                    id: id("taskitem"),
                    task_list_id: new_task_list_id.clone(),
                    conversation_id: new_conversation_id.clone(),
                    ..item
                })
                .collect(),
            ..task_list
        })
    });

    state.conversations.push(new_conversation.clone());
    state
        .messages
        .insert(new_conversation_id.clone(), new_messages.clone());
    for run in &new_runs {
        state.runs.insert(run.id.clone(), run.clone());
    }
    state
        .tool_calls
        .insert(new_conversation_id.clone(), new_tool_calls.clone());
    if let Some(task_list) = &new_task_list {
        state
            .task_lists_by_conversation_id
            .insert(new_conversation_id.clone(), task_list.clone());
    }
    state
        .subagent_runs_by_conversation_id
        .insert(new_conversation_id.clone(), new_subagent_runs.clone());
    if !db_path.as_os_str().is_empty() {
        persist_conversation_snapshot_db(
            &db_path,
            &new_conversation,
            &new_messages,
            &new_runs,
            &new_tool_calls,
            &new_task_list,
            &new_subagent_runs,
        )?;
    }
    refresh_tray_menu(&app, &state.conversations);
    emit_conversation_upserted(&app, &new_conversation);
    Ok(ConversationSnapshot {
        conversation: new_conversation,
        messages: new_messages,
        runs: new_runs,
        tool_calls: new_tool_calls,
        task_list: new_task_list,
        subagent_runs: new_subagent_runs,
    })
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
    let agents_snapshot = state_guard.agents.clone();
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
    let selected_agent = payload.agent_id.as_ref().and_then(|agent_id| {
        agents_snapshot
            .iter()
            .find(|agent| agent.id == *agent_id && agent.enabled)
            .cloned()
    });
    let agent_tool_access = selected_agent
        .as_ref()
        .map(|agent| normalize_tool_access(&agent.tool_access).to_string())
        .unwrap_or_else(|| "all".into());
    let system_prompt =
        compose_agent_system_prompt(conversation.system_prompt.clone(), selected_agent.as_ref());
    let provider_id = conversation.provider_id.clone();
    let model_id_for_messages = conversation.model_id.clone();
    let conversation_snapshot = conversation.clone();
    let recovering_from_max_turns = latest_run_was_max_turn_interruption(
        state_guard
            .runs
            .values()
            .filter(|run| run.conversation_id == conversation_id_for_messages)
            .cloned()
            .collect::<Vec<_>>(),
    );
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
        turn_boundary: false,
        tool_intro: false,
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
        turn_boundary: false,
        tool_intro: false,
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
        .filter(|item| {
            item.enabled && model_config_for_provider_model(item, &model_id_for_messages).enabled
        })
        .cloned();
    let api_key = provider
        .as_ref()
        .and_then(|provider| provider.api_key.clone());
    let model_params = provider
        .as_ref()
        .map(|provider| {
            resolve_model_params(
                provider,
                &model_id_for_messages,
                temperature,
                top_p,
                max_tokens,
                None,
            )
        })
        .unwrap_or(ResolvedModelParams {
            temperature,
            top_p,
            max_tokens,
            disable_thinking: false,
        });
    let model_capabilities = provider
        .as_ref()
        .map(|provider| resolve_model_capabilities(provider, &model_id_for_messages))
        .unwrap_or(ResolvedModelCapabilities {
            context_length: 128_000,
            max_completion_tokens: None,
            reserved_output_tokens: default_reserved_output_tokens(),
            reserved_compression_tokens: default_reserved_compression_tokens(),
        });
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
            "agentId": selected_agent.as_ref().map(|agent| agent.id.as_str()),
            "agentSlug": selected_agent.as_ref().map(|agent| agent.slug.as_str()),
            "quickPanelMcpEnabled": conversation_snapshot.quick_panel_mcp_enabled,
            "recoveringFromMaxTurns": recovering_from_max_turns,
            "historyLen": history.len(),
            "temperature": temperature,
            "promptLen": payload.content.len(),
            "promptPreview": preview(&payload.content, 500),
        }),
    );
    let run_trace_node = new_trace_node(
        trace_run_id(&run.id),
        None,
        conversation_id.clone(),
        Some(run.id.clone()),
        Some(message_id.clone()),
        Some(run.id.clone()),
        "run",
        "Run".into(),
        "running",
        Some(json!({
            "userMessageId": &user_message.id,
            "assistantMessageId": &message_id,
            "prompt": &payload.content,
        })),
        None,
        None,
        Some(json!({
            "providerId": &provider_id,
            "modelId": &model_id,
            "agentId": selected_agent.as_ref().map(|agent| agent.id.as_str()),
            "quickPanelMcpEnabled": conversation_snapshot.quick_panel_mcp_enabled,
            "recoveringFromMaxTurns": recovering_from_max_turns,
        })),
        run.created_at.clone(),
        None,
    );
    state_guard
        .trace_nodes_by_conversation_id
        .entry(conversation_id.clone())
        .or_default()
        .push(run_trace_node.clone());
    if !db_path.as_os_str().is_empty() {
        if let Err(error) = insert_trace_node_db(&db_path, &run_trace_node) {
            log_trace_write_error(&app, &run_trace_node, error);
        }
    }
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
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "trace_node.upserted".into(),
            conversation_id: conversation_id.clone(),
            run_id: run_id.clone(),
            message_id: Some(message_id.clone()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: Some(run_trace_node),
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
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
                    model_params,
                    model_capabilities,
                    agent_tool_access,
                    payload.content.clone(),
                    recovering_from_max_turns,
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
    let mut updated_subagent_runs = Vec::new();
    let mut resolved_approval_tool_call_ids = Vec::new();
    let mut approval_ids_to_remove = Vec::new();
    let mut option_confirmations_to_resolve = Vec::new();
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
    if let Some(subagent_runs) = state
        .subagent_runs_by_conversation_id
        .get_mut(&conversation_id)
    {
        for subagent_run in subagent_runs.iter_mut().filter(|item| {
            item.parent_run_id == run_id && (item.status == "queued" || item.status == "running")
        }) {
            subagent_run.status = "cancelled".into();
            subagent_run.error = Some("Parent run was cancelled.".into());
            subagent_run.finished_at = Some(now());
            updated_subagent_runs.push(subagent_run.clone());
        }
    }
    for approval_id in approval_ids_to_remove {
        if let Some(sender) = state.mcp_tool_approvals.remove(&approval_id) {
            let _ = sender.send(false);
        }
    }
    if let Some(confirmations) = state
        .option_confirmations_by_conversation_id
        .get_mut(&conversation_id)
    {
        let mut retained = Vec::new();
        for confirmation in confirmations.drain(..) {
            if confirmation.run_id == run_id {
                option_confirmations_to_resolve.push(confirmation);
            } else {
                retained.push(confirmation);
            }
        }
        *confirmations = retained;
    }
    for confirmation in &option_confirmations_to_resolve {
        if let Some(sender) = state
            .option_confirmation_senders
            .remove(&confirmation.confirmation_id)
        {
            let _ = sender.send(OptionConfirmationResponse {
                selected_option_id: None,
                label: None,
                custom_value: None,
                cancelled: true,
            });
        }
    }
    let resolved_option_confirmations = option_confirmations_to_resolve
        .into_iter()
        .map(|mut confirmation| {
            confirmation.cancelled = Some(true);
            confirmation.resolved_at = Some(now());
            confirmation
        })
        .collect::<Vec<_>>();
    if !db_path.as_os_str().is_empty() {
        insert_run_db(&db_path, &run)?;
        for confirmation in &resolved_option_confirmations {
            save_option_confirmation_db(&db_path, confirmation)?;
        }
        let conn = open_database(&db_path)?;
        conn.execute(
            "UPDATE tool_calls SET status = 'cancelled', approval_status = CASE WHEN approval_status = 'pending' THEN 'cancelled' ELSE approval_status END, updated_at = ?1 WHERE run_id = ?2 AND status IN ('running', 'waitingApproval')",
            params![now(), run_id],
        )
        .map_err(|error| format!("Failed to cancel tool calls: {error}"))?;
        conn.execute(
            "UPDATE subagent_runs SET status = 'cancelled', error = COALESCE(error, 'Parent run was cancelled.'), finished_at = ?1 WHERE parent_run_id = ?2 AND status IN ('queued', 'running')",
            params![now(), run_id],
        )
        .map_err(|error| format!("Failed to cancel subagent runs: {error}"))?;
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
            "resolvedOptionConfirmations": resolved_option_confirmations.len(),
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
    }
    for tool_call in updated_tool_calls {
        let tool_trace_node = new_trace_node(
            trace_tool_id(&tool_call.id),
            Some(trace_model_id(&tool_call.run_id)),
            tool_call.conversation_id.clone(),
            Some(tool_call.run_id.clone()),
            Some(tool_call.message_id.clone()),
            Some(tool_call.id.clone()),
            "tool",
            format!("{} / {}", tool_call.server_name, tool_call.tool_name),
            &tool_call.status,
            Some(tool_call.arguments.clone()),
            tool_call
                .result
                .as_ref()
                .map(|result| json!({ "result": result })),
            tool_call.error.clone(),
            None,
            tool_call.created_at.clone(),
            trace_finished_at_for_status(&tool_call.status, &tool_call.updated_at),
        );
        state
            .trace_nodes_by_conversation_id
            .entry(conversation_id.clone())
            .or_default()
            .push(tool_trace_node.clone());
        if !db_path.as_os_str().is_empty() {
            let _ = insert_trace_node_db(&db_path, &tool_trace_node);
        }
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "trace_node.upserted".into(),
                conversation_id: conversation_id.clone(),
                run_id: run.id.clone(),
                message_id: Some(tool_call.message_id.clone()),
                tool_call_id: Some(tool_call.id.clone()),
                delta: None,
                message: None,
                run: None,
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: Some(tool_trace_node),
            },
        );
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
    }
    for subagent_run in updated_subagent_runs {
        emit_subagent_event(&app, "subagent.cancelled", &subagent_run);
    }
    for confirmation in resolved_option_confirmations {
        let confirmation_trace_node = new_trace_node(
            trace_confirmation_id(&confirmation.confirmation_id),
            Some(trace_parent_for_child(
                &confirmation.run_id,
                confirmation.subagent_run_id.as_deref(),
            )),
            confirmation.conversation_id.clone(),
            Some(confirmation.run_id.clone()),
            Some(confirmation.message_id.clone()),
            Some(confirmation.confirmation_id.clone()),
            "confirmation",
            "Confirm options".into(),
            "cancelled",
            Some(json!({
                "question": confirmation.question,
                "options": confirmation.options,
                "allowCustom": confirmation.allow_custom,
            })),
            Some(json!({ "cancelled": true })),
            None,
            None,
            confirmation.created_at.clone(),
            confirmation.resolved_at.clone(),
        );
        state
            .trace_nodes_by_conversation_id
            .entry(conversation_id.clone())
            .or_default()
            .push(confirmation_trace_node.clone());
        if !db_path.as_os_str().is_empty() {
            let _ = insert_trace_node_db(&db_path, &confirmation_trace_node);
        }
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "trace_node.upserted".into(),
                conversation_id: conversation_id.clone(),
                run_id: run.id.clone(),
                message_id: Some(confirmation.message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: None,
                run: None,
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: Some(confirmation_trace_node),
            },
        );
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "option_confirmation.resolved".into(),
                conversation_id: conversation_id.clone(),
                run_id: run.id.clone(),
                message_id: Some(confirmation.message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run.clone()),
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: Some(confirmation),
                trace_node: None,
            },
        );
    }
    let run_trace_node = new_trace_node(
        trace_run_id(&run.id),
        None,
        conversation_id.clone(),
        Some(run.id.clone()),
        message_id.clone(),
        Some(run.id.clone()),
        "run",
        "Run".into(),
        "cancelled",
        None,
        None,
        run.error.clone(),
        None,
        run.created_at.clone(),
        Some(run.updated_at.clone()),
    );
    state
        .trace_nodes_by_conversation_id
        .entry(conversation_id.clone())
        .or_default()
        .push(run_trace_node.clone());
    if !db_path.as_os_str().is_empty() {
        let _ = insert_trace_node_db(&db_path, &run_trace_node);
    }
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "run.finished".into(),
            conversation_id: conversation_id.clone(),
            run_id: run.id.clone(),
            message_id: message_id.clone(),
            tool_call_id: None,
            delta: None,
            message: None,
            run: Some(run.clone()),
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    emit_run_event(
        &app,
        AppRunEvent {
            event_type: "trace_node.upserted".into(),
            conversation_id,
            run_id: run.id.clone(),
            message_id,
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: Some(run_trace_node),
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

fn resolve_model_params(
    provider: &ProviderConfig,
    model_id: &str,
    fallback_temperature: f32,
    fallback_top_p: Option<f32>,
    fallback_max_tokens: Option<u32>,
    force_mode: Option<&str>,
) -> ResolvedModelParams {
    let config = model_config_for_provider_model(provider, model_id);
    let requested_mode = force_mode.unwrap_or(config.default_mode.as_str());
    let mode = if requested_mode == "thinking" && config.thinking_enabled {
        "thinking"
    } else if !config.normal_enabled && config.thinking_enabled {
        "thinking"
    } else {
        "normal"
    };
    let params = if mode == "thinking" {
        &config.thinking
    } else {
        &config.normal
    };
    let provider_forces_disable = should_disable_thinking_for_provider_model(provider, model_id);
    let disable_thinking = params.disable_thinking.unwrap_or(provider_forces_disable);
    let requested_temperature = params.temperature.unwrap_or(fallback_temperature);
    ResolvedModelParams {
        temperature: normalize_temperature_for_provider_model(
            provider,
            model_id,
            requested_temperature,
            disable_thinking,
        ),
        top_p: params.top_p.or(fallback_top_p),
        max_tokens: params.max_tokens.or(fallback_max_tokens),
        disable_thinking,
    }
}

fn resolve_model_capabilities(
    provider: &ProviderConfig,
    model_id: &str,
) -> ResolvedModelCapabilities {
    let config = model_config_for_provider_model(provider, model_id);
    let context_length = config.context_length.unwrap_or(128_000).max(8_192);
    let reserved_output_tokens = config
        .reserved_output_tokens
        .max(config.max_completion_tokens.unwrap_or(0).min(4096))
        .max(default_reserved_output_tokens())
        .min(context_length.saturating_sub(1024).max(1024));
    let reserved_compression_tokens = config
        .reserved_compression_tokens
        .max(default_reserved_compression_tokens())
        .min(
            context_length
                .saturating_sub(reserved_output_tokens)
                .saturating_sub(1024)
                .max(1024),
        );
    ResolvedModelCapabilities {
        context_length,
        max_completion_tokens: config.max_completion_tokens,
        reserved_output_tokens,
        reserved_compression_tokens,
    }
}

fn usage_event_trace_json(event: &UsageEvent) -> Value {
    json!({
        "usageEventId": event.id,
        "inputTokens": event.input_tokens,
        "outputTokens": event.output_tokens,
        "totalTokens": event.total_tokens,
        "reasoningTokens": event.reasoning_tokens,
        "cacheReadTokens": event.cache_read_tokens,
        "cacheWriteTokens": event.cache_write_tokens,
        "missingUsage": event.missing_usage,
        "createdAt": event.created_at,
    })
}

fn usage_events_trace_summary(events: &[UsageEvent]) -> Value {
    let summary = usage_summary_from_events(
        events
            .first()
            .map(|event| event.conversation_id.as_str())
            .unwrap_or_default(),
        events,
    );
    json!({
        "eventCount": summary.event_count,
        "missingUsageCount": summary.missing_usage_count,
        "inputTokens": summary.input_tokens,
        "outputTokens": summary.output_tokens,
        "totalTokens": summary.total_tokens,
        "reasoningTokens": summary.reasoning_tokens,
        "cacheReadTokens": summary.cache_read_tokens,
        "cacheWriteTokens": summary.cache_write_tokens,
        "latestCreatedAt": summary.latest_created_at,
        "events": events.iter().map(usage_event_trace_json).collect::<Vec<_>>(),
    })
}

async fn run_usage_trace_summary(state: &AppState, run_id: &str, conversation_id: &str) -> Value {
    let events = {
        let state = state.lock().await;
        state
            .usage_events_by_conversation_id
            .get(conversation_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|event| event.run_id == run_id)
            .collect::<Vec<_>>()
    };
    usage_events_trace_summary(&events)
}

async fn record_usage_event(app: &AppHandle, state: &AppState, event: UsageEvent) {
    let (db_path, log_path) = {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let log_path = state.log_path.clone();
        state
            .usage_events_by_conversation_id
            .entry(event.conversation_id.clone())
            .or_default()
            .push(event.clone());
        (db_path, log_path)
    };
    if !db_path.as_os_str().is_empty() {
        if let Err(error) = insert_usage_event_db(&db_path, &event) {
            write_debug_log(
                &log_path,
                "usage_event.save_error",
                json!({
                    "conversationId": event.conversation_id,
                    "runId": event.run_id,
                    "error": error,
                }),
            );
            return;
        }
    }
    let _ = app.emit("app://usage-updated", event);
}

fn estimate_text_tokens(content: &str) -> u32 {
    let chars = content.chars().count() as f64;
    let words = content.split_whitespace().count() as f64;
    (chars / 3.6).ceil().max(words * 1.35).max(1.0) as u32
}

fn estimate_rig_message_tokens(message: &Message) -> u32 {
    estimate_text_tokens(&message.content).saturating_add(6)
}

fn estimate_rig_wire_message_tokens(message: &RigMessage) -> u32 {
    estimate_text_tokens(&format!("{message:?}")).saturating_add(6)
}

fn document_stats_json(path: &PathBuf, document: &LibraryDocument) -> Value {
    let chunk_count = open_database(path)
        .and_then(|conn| {
            conn.query_row(
                "SELECT COUNT(*) FROM document_chunks WHERE document_id = ?1",
                params![document.id],
                |row| row.get::<_, i64>(0),
            )
            .map_err(|error| format!("Failed to count document chunks: {error}"))
        })
        .unwrap_or_else(|_| split_document_chunks(&document.content).len() as i64);
    json!({
        "charCount": document.content.chars().count(),
        "lineCount": document.content.lines().count(),
        "tokenEstimate": estimate_tokens(&document.content),
        "chunkCount": chunk_count.max(0),
    })
}

fn document_stats_detail(path: &PathBuf, document: &LibraryDocument) -> String {
    let stats = document_stats_json(path, document);
    let line_count = stats
        .get("lineCount")
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    let char_count = stats
        .get("charCount")
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    let chunk_count = stats
        .get("chunkCount")
        .and_then(|value| value.as_u64())
        .unwrap_or(0);
    format!("{line_count} 行，{char_count} 字符，{chunk_count} 个索引块")
}

fn document_headings_json(path: &PathBuf, document_id: &str) -> Vec<Value> {
    let Ok(conn) = open_database(path) else {
        return Vec::new();
    };
    let Ok(mut stmt) = conn.prepare(
        "SELECT id, position, heading, token_estimate FROM document_chunks WHERE document_id = ?1 ORDER BY position ASC",
    ) else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(params![document_id], |row| {
        Ok(json!({
            "chunkId": row.get::<_, String>(0)?,
            "position": row.get::<_, i64>(1)?,
            "heading": row.get::<_, Option<String>>(2)?,
            "tokenEstimate": row.get::<_, i64>(3)?,
        }))
    }) else {
        return Vec::new();
    };
    rows.filter_map(Result::ok).collect()
}

fn document_summary_for_llm(path: &PathBuf, document: &LibraryDocument) -> Value {
    let headings = document_headings_json(path, &document.id);
    json!({
        "documentId": document.id,
        "collectionId": document.collection_id,
        "title": document.title,
        "mode": "summary",
        "summary": document.summary.clone().unwrap_or_else(|| document_summary(&document.content)),
        "stats": document_stats_json(path, document),
        "headings": headings,
        "note": "Use read_document with mode=chunks and specific chunkIds or heading only if exact source text is needed. Avoid mode=full unless the user explicitly asks for the full text."
    })
}

fn build_context_compaction_summary(
    removed: &[Message],
    retained_count: usize,
    budget: u32,
    before_tokens: u32,
) -> String {
    let user_count = removed
        .iter()
        .filter(|message| message.role == "user")
        .count();
    let assistant_count = removed
        .iter()
        .filter(|message| message.role == "assistant")
        .count();
    let highlights = removed
        .iter()
        .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
        .take(18)
        .map(|message| {
            let role = if message.role == "user" {
                "用户"
            } else {
                "助手"
            };
            format!("- {role}: {}", preview(message.content.trim(), 220))
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "上下文已自动压缩。\n\n压缩原因：历史上下文估算 {before_tokens} tokens，超过当前模型输入预算 {budget} tokens。\n\n压缩范围：较早的 {user_count} 条用户消息与 {assistant_count} 条助手消息已合并为摘要；最近 {retained_count} 条消息保留原文。\n\n摘要：\n{}",
        if highlights.trim().is_empty() {
            "- 较早消息没有可提取的文本内容。".into()
        } else {
            highlights
        }
    )
}

fn is_context_compaction_message(message: &Message) -> bool {
    message.role == "internal" && message.content.starts_with("上下文已自动压缩。")
}

fn compact_history_for_context(
    history: Vec<Message>,
    preamble: &str,
    current_prompt: &str,
    capabilities: &ResolvedModelCapabilities,
    latest_real_input_tokens: Option<u64>,
) -> (Vec<Message>, Option<String>, u32, u32) {
    let input_budget = capabilities
        .context_length
        .saturating_sub(capabilities.reserved_output_tokens)
        .saturating_sub(capabilities.reserved_compression_tokens)
        .max(1024);
    let fixed_tokens = estimate_text_tokens(preamble)
        .saturating_add(estimate_text_tokens(current_prompt))
        .saturating_add(512);
    let history_tokens = history
        .iter()
        .map(estimate_rig_message_tokens)
        .fold(0_u32, u32::saturating_add);
    let before_tokens = fixed_tokens.saturating_add(history_tokens);
    let real_input_over_budget = latest_real_input_tokens
        .and_then(|tokens| u32::try_from(tokens).ok())
        .is_some_and(|tokens| tokens >= input_budget);
    if !real_input_over_budget && (before_tokens <= input_budget || history.len() <= 10) {
        return (history, None, input_budget, before_tokens);
    }

    let retain_count = history.len().min(8);
    let split_at = history.len().saturating_sub(retain_count);
    let removed = history[..split_at].to_vec();
    let retained = history[split_at..].to_vec();
    let summary =
        build_context_compaction_summary(&removed, retain_count, input_budget, before_tokens);
    let summary_message = Message {
        id: id("msg"),
        conversation_id: removed
            .first()
            .map(|message| message.conversation_id.clone())
            .or_else(|| {
                retained
                    .first()
                    .map(|message| message.conversation_id.clone())
            })
            .unwrap_or_default(),
        run_id: None,
        sequence: removed
            .last()
            .map(|message| message.sequence)
            .unwrap_or_default()
            .saturating_add(1),
        role: "assistant".into(),
        content: summary.clone(),
        status: "done".into(),
        provider_id: retained
            .last()
            .or_else(|| removed.last())
            .map(|message| message.provider_id.clone())
            .unwrap_or_default(),
        model_id: retained
            .last()
            .or_else(|| removed.last())
            .map(|message| message.model_id.clone())
            .unwrap_or_default(),
        token_usage: None,
        error: None,
        turn_boundary: true,
        tool_intro: false,
    };
    let mut compacted = vec![summary_message];
    compacted.extend(retained);
    (compacted, Some(summary), input_budget, before_tokens)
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

    let (title_max_tokens, model_params) = {
        let state = state.lock().await;
        (
            system_number(
                &state.system_config,
                "title.maxTokens",
                TITLE_GENERATION_MAX_TOKENS as f64,
            )
            .round()
            .clamp(8.0, 256.0) as u32,
            resolve_model_params(&provider, &model_id, 0.2, None, None, Some("normal")),
        )
    };
    let mut builder = client
        .agent(model_id.clone())
        .preamble("为用户的第一条消息生成一个简短、自然的会话标题。只输出标题本身，不要引号，不要解释，不要标点结尾。标题最多 16 个中文字符或 8 个英文单词。")
        .temperature(model_params.temperature as f64)
        .max_tokens(title_max_tokens as u64);
    if model_params.disable_thinking {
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

fn build_tray_menu(
    app: &AppHandle,
    conversations: &[Conversation],
) -> Result<Menu<tauri::Wry>, String> {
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
                format!(
                    "{}…",
                    conversation.title.chars().take(28).collect::<String>()
                )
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
        let refs = items
            .iter()
            .map(|item| item as &dyn tauri::menu::IsMenuItem<_>)
            .collect::<Vec<_>>();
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
    let should_temporarily_disable_main_focus = main_window.as_ref().is_some_and(|window| {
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
                description: "Create or replace the current conversation task list for the assistant's own multi-step execution work. Use early for complex work you will actively execute or update. Do not use for user-owned TODO lists, recipes, ordinary step lists, or casual planning requests.".into(),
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
            let input: TaskListToolInput = serde_json::from_str(&args).map_err(|error| {
                ToolError::ToolCallError(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("Invalid task list payload: {error}"),
                )))
            })?;
            let task_list = upsert_task_list_snapshot(&self.app, &self.state, &self.ctx, input)
                .await
                .map_err(|error| {
                    ToolError::ToolCallError(Box::new(std::io::Error::other(error)))
                })?;
            Ok(match task_list {
                Some(task_list) => {
                    format!("Updated task list with {} item(s).", task_list.items.len())
                }
                None => "Skipped task list update because no task items were provided.".into(),
            })
        }
        .boxed()
    }
}

impl ToolDyn for SubagentRigTool {
    fn name(&self) -> String {
        "delegate_subagents".into()
    }

    fn definition<'a>(&'a self, _prompt: String) -> BoxFuture<'a, ToolDefinition> {
        async move {
            ToolDefinition {
                name: "delegate_subagents".into(),
                description: "Run one or more temporary focused subagents and return structured results. For complex work with independent subtasks, put them in one call so they run in parallel. Use dependsOn only for real dependencies. Each subagent must have a narrow deliverable and must not duplicate the main agent's orchestration role.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "tasks": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string", "description": "Stable local id for dependency references, such as planning_a or review_b." },
                                    "name": { "type": "string", "description": "Short display name for the subagent." },
                                    "kind": {
                                        "type": "string",
                                        "enum": ["planner", "reviewer", "researcher", "worker", "agent"],
                                        "description": "Explicit subagent type label for UI display. Use planner for planning, reviewer for review/audit, researcher for research, worker for execution, agent for other focused roles."
                                    },
                                    "rolePrompt": { "type": "string", "description": "Role and operating instructions for this subagent. Include any requirement to ask the user with confirm_options directly if blocked." },
                                    "task": { "type": "string", "description": "Specific task and concrete deliverable for the subagent to complete." },
                                    "contextSummary": { "type": "string", "description": "Only the context needed for this task." },
                                    "dependsOn": {
                                        "type": "array",
                                        "items": { "type": "string" },
                                        "description": "Local task ids this subagent depends on."
                                    },
                                    "toolAccess": {
                                        "type": "string",
                                        "enum": ["none", "readOnly", "all"],
                                        "description": "Requested tool access. It will be capped by the active agent permission."
                                    }
                                },
                                "required": ["name", "kind", "rolePrompt", "task"],
                                "additionalProperties": false
                            }
                        }
                    },
                    "required": ["tasks"],
                    "additionalProperties": false
                }),
            }
        }
        .boxed()
    }

    fn call<'a>(&'a self, args: String) -> BoxFuture<'a, Result<String, ToolError>> {
        async move {
            let input: DelegateSubagentsInput = serde_json::from_str(&args).map_err(|error| {
                ToolError::ToolCallError(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("Invalid subagent batch payload: {error}"),
                )))
            })?;
            run_subagent_batch_tool(self, input)
                .await
                .map_err(|error| ToolError::ToolCallError(Box::new(std::io::Error::other(error))))
        }
        .boxed()
    }
}

impl ToolDyn for OptionConfirmationRigTool {
    fn name(&self) -> String {
        "confirm_options".into()
    }

    fn definition<'a>(&'a self, _prompt: String) -> BoxFuture<'a, ToolDefinition> {
        async move {
            ToolDefinition {
                name: "confirm_options".into(),
                description: "Ask the user to choose from a small set of options, with optional custom input. Use whenever you intend to pause for the user's answer before continuing: choices, clarifications, preferences, approvals, or direction-setting questions. Do not use for obvious or low-risk defaults when you can state an assumption and proceed.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The concrete decision the user needs to make."
                        },
                        "options": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 8,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string", "description": "Stable option id." },
                                    "label": { "type": "string", "description": "Short option label shown in the UI." },
                                    "description": { "type": "string", "description": "Optional one sentence detail." }
                                },
                                "required": ["id", "label"],
                                "additionalProperties": false
                            }
                        },
                        "allowCustom": {
                            "type": "boolean",
                            "description": "Whether the user may enter a custom answer. Defaults to true."
                        }
                    },
                    "required": ["question", "options"],
                    "additionalProperties": false
                }),
            }
        }
        .boxed()
    }

    fn call<'a>(&'a self, args: String) -> BoxFuture<'a, Result<String, ToolError>> {
        async move {
            if !self.ctx.option_confirmation_enabled {
                return Err(ToolError::ToolCallError(Box::new(std::io::Error::other(
                    "Option confirmation is not available in this conversation.",
                ))));
            }
            let input: ConfirmOptionsToolInput = serde_json::from_str(&args).map_err(|error| {
                ToolError::ToolCallError(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("Invalid option confirmation payload: {error}"),
                )))
            })?;
            let message_id = self.current_message_id().await;
            let response = wait_for_option_confirmation(
                &self.app,
                &self.state,
                &self.ctx,
                &message_id,
                &self.source,
                self.subagent_run_id.clone(),
                self.subagent_name.clone(),
                input,
            )
            .await
            .map_err(|error| ToolError::ToolCallError(Box::new(std::io::Error::other(error))))?;
            serde_json::to_string_pretty(&response)
                .map_err(|error| ToolError::ToolCallError(Box::new(std::io::Error::other(error))))
        }
        .boxed()
    }
}

impl OptionConfirmationRigTool {
    async fn current_message_id(&self) -> String {
        if let Some(hook_state) = &self.hook_state {
            let message_id = hook_state.lock().await.current_assistant_message_id.clone();
            if !message_id.is_empty() {
                return message_id;
            }
        }
        self.message_id.clone()
    }
}

impl ToolDyn for DocumentLibraryRigTool {
    fn name(&self) -> String {
        match self.kind {
            DocumentToolKind::ListCollections => "list_document_collections",
            DocumentToolKind::SearchDocuments => "search_documents",
            DocumentToolKind::ReadDocumentSummary => "read_document_summary",
            DocumentToolKind::ReadDocument => "read_document",
            DocumentToolKind::CreateCollection => "create_document_collection",
            DocumentToolKind::CreateDocument => "create_document",
            DocumentToolKind::UpdateDocument => "update_document",
            DocumentToolKind::PatchDocument => "patch_document",
            DocumentToolKind::DeleteDocument => "delete_document",
        }
        .into()
    }

    fn definition<'a>(&'a self, _prompt: String) -> BoxFuture<'a, ToolDefinition> {
        async move {
            let (name, description, parameters) = match self.kind {
                DocumentToolKind::ListCollections => (
                    "list_document_collections",
                    "List available document collections with compact metadata.",
                    json!({ "type": "object", "properties": {}, "additionalProperties": false }),
                ),
                DocumentToolKind::SearchDocuments => (
                    "search_documents",
                    "Search the local document library. If this conversation already has active document collections, search is automatically scoped to those collections unless collectionIds narrows that active scope. Returns compact snippets and ids; it does not return full document content.",
                    json!({
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "collectionIds": { "type": "array", "items": { "type": "string" } },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 10 }
                        },
                        "required": ["query"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::ReadDocument => (
                    "read_document",
                    "Read a document in a token-controlled way. Default to summary. Prefer summary first, then chunks with specific chunkIds or heading. Use full only when the user explicitly asks for the full text or exact full-text work is unavoidable.",
                    json!({
                        "type": "object",
                        "properties": {
                            "documentId": { "type": "string" },
                            "mode": { "type": "string", "enum": ["summary", "chunks", "full"] },
                            "maxChars": { "type": "integer", "minimum": 200, "maximum": 12000 },
                            "chunkIds": { "type": "array", "items": { "type": "string" }, "description": "Specific chunk ids to read when mode=chunks." },
                            "heading": { "type": "string", "description": "Heading text filter when mode=chunks." },
                            "offset": { "type": "integer", "minimum": 0 },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 12 }
                        },
                        "required": ["documentId"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::ReadDocumentSummary => (
                    "read_document_summary",
                    "Get a compact document summary, headings, and statistics without returning body text. Use this before reading document chunks or full content.",
                    json!({
                        "type": "object",
                        "properties": {
                            "documentId": { "type": "string" }
                        },
                        "required": ["documentId"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::CreateCollection => (
                    "create_document_collection",
                    "Create or update a document collection in the local document library.",
                    json!({
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "name": { "type": "string" },
                            "description": { "type": "string" }
                        },
                        "required": ["name"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::CreateDocument => (
                    "create_document",
                    "Create a Markdown/plain-text document in a collection. For long-form outputs, create the document with empty or short placeholder content first, then use patch_document append operations in chunks instead of sending the full body here.",
                    json!({
                        "type": "object",
                        "properties": {
                            "collectionId": { "type": "string" },
                            "title": { "type": "string" },
                            "content": {
                                "type": "string",
                                "description": "Optional initial content. Keep this short; for long content, omit or use an empty string and append chunks with patch_document."
                            },
                            "summary": { "type": "string" }
                        },
                        "required": ["collectionId", "title"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::UpdateDocument => (
                    "update_document",
                    "Replace an existing Markdown/plain-text document with full content. Prefer patch_document for small edits to long documents.",
                    json!({
                        "type": "object",
                        "properties": {
                            "id": { "type": "string" },
                            "collectionId": { "type": "string" },
                            "title": { "type": "string" },
                            "content": { "type": "string" },
                            "summary": { "type": "string" }
                        },
                        "required": ["id", "collectionId", "title", "content"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::PatchDocument => (
                    "patch_document",
                    "Patch an existing document with small exact-text operations. For long-form generation, append content in multiple chunks with op=append instead of sending one huge create_document/update_document JSON payload. Each target must match exactly for non-append operations.",
                    json!({
                        "type": "object",
                        "properties": {
                            "documentId": { "type": "string" },
                            "title": { "type": "string", "description": "Optional new title." },
                            "summary": { "type": "string", "description": "Optional new summary. If omitted, a summary is regenerated from patched content." },
                            "operations": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": 50,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "op": {
                                            "type": "string",
                                            "enum": ["replace", "insertBefore", "insertAfter", "append", "prepend"]
                                        },
                                        "target": {
                                            "type": "string",
                                            "description": "Exact text anchor for replace/insertBefore/insertAfter."
                                        },
                                        "replacement": {
                                            "type": "string",
                                            "description": "Replacement text for replace."
                                        },
                                        "text": {
                                            "type": "string",
                                            "description": "Inserted text for insertBefore/insertAfter/append/prepend."
                                        },
                                        "occurrence": {
                                            "type": "integer",
                                            "minimum": 1,
                                            "description": "1-based match index when target appears multiple times."
                                        }
                                    },
                                    "required": ["op"],
                                    "additionalProperties": false
                                }
                            }
                        },
                        "required": ["documentId", "operations"],
                        "additionalProperties": false
                    }),
                ),
                DocumentToolKind::DeleteDocument => (
                    "delete_document",
                    "Delete a document from the local library. This is destructive and always requires user confirmation.",
                    json!({
                        "type": "object",
                        "properties": { "documentId": { "type": "string" } },
                        "required": ["documentId"],
                        "additionalProperties": false
                    }),
                ),
            };
            ToolDefinition {
                name: name.into(),
                description: description.into(),
                parameters,
            }
        }
        .boxed()
    }

    fn call<'a>(&'a self, args: String) -> BoxFuture<'a, Result<String, ToolError>> {
        async move {
            run_document_tool(self, &args)
                .await
                .map_err(|error| ToolError::ToolCallError(Box::new(std::io::Error::other(error))))
        }
        .boxed()
    }
}

impl DocumentLibraryRigTool {
    async fn current_message_id(&self) -> String {
        if let Some(hook_state) = &self.hook_state {
            let message_id = hook_state.lock().await.current_assistant_message_id.clone();
            if !message_id.is_empty() {
                return message_id;
            }
        }
        self.message_id.clone()
    }
}

async fn run_document_tool(tool: &DocumentLibraryRigTool, args: &str) -> Result<String, String> {
    let db_path = tool.state.lock().await.db_path.clone();
    let message_id = tool.current_message_id().await;
    if db_path.as_os_str().is_empty() {
        return Err("Document library database is not available.".into());
    }
    let active_scope = active_document_collection_ids_db(&db_path, &tool.ctx.conversation_id)?;
    match tool.kind {
        DocumentToolKind::ListCollections => {
            let collections = list_document_collections_db(&db_path)?;
            let detail = format!("已列出 {} 个文档合集。", collections.len());
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                "list_collections",
                "done",
                None,
                None,
                Some(detail),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(
                serde_json::to_string_pretty(&json!({ "collections": collections }))
                    .unwrap_or_else(|_| "{}".into()),
            )
        }
        DocumentToolKind::SearchDocuments => {
            let mut input: DocumentSearchInput = serde_json::from_str(args)
                .map_err(|error| format!("Invalid document search payload: {error}"))?;
            let query = input.query.clone();
            let (collection_ids, scoped) =
                scoped_document_collection_ids(&active_scope, input.collection_ids.take());
            input.collection_ids = collection_ids;
            if scoped
                && input
                    .collection_ids
                    .as_ref()
                    .is_some_and(|ids| ids.is_empty())
            {
                let results = json!({
                    "matches": [],
                    "fallbackDocuments": [],
                    "scoped": true,
                    "activeCollectionIds": active_scope.iter().cloned().collect::<Vec<_>>(),
                    "note": "Requested collectionIds are outside this conversation's active document scope."
                });
                let activity = document_activity(
                    &tool.ctx,
                    &message_id,
                    &tool.source,
                    tool.subagent_run_id.clone(),
                    tool.subagent_name.clone(),
                    "search_documents",
                    "done",
                    None,
                    None,
                    Some(format!("搜索「{query}」被限制在当前会话活跃文档集合内。")),
                    None,
                );
                save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
                return Ok(serde_json::to_string_pretty(&json!({ "results": results }))
                    .unwrap_or_else(|_| "{}".into()));
            }
            let results = search_documents_db(&db_path, input)?;
            let count = results
                .get("matches")
                .and_then(|value| value.as_array())
                .map(|items| items.len())
                .or_else(|| results.as_array().map(|items| items.len()))
                .unwrap_or(0);
            let fallback_count = results
                .get("fallbackDocuments")
                .and_then(|value| value.as_array())
                .map(|items| items.len())
                .unwrap_or(0);
            let detail = if count > 0 {
                format!("搜索「{query}」，命中 {count} 条片段。")
            } else {
                format!("搜索「{query}」无精确命中，返回 {fallback_count} 篇可用文档摘要。")
            };
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                "search_documents",
                "done",
                None,
                None,
                Some(detail),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(serde_json::to_string_pretty(&json!({ "results": results }))
                .unwrap_or_else(|_| "{}".into()))
        }
        DocumentToolKind::ReadDocumentSummary | DocumentToolKind::ReadDocument => {
            let mut input: DocumentReadInput = serde_json::from_str(args)
                .map_err(|error| format!("Invalid document read payload: {error}"))?;
            let document = load_document_db(&db_path, &input.document_id)?
                .ok_or_else(|| "Document not found.".to_string())?;
            if !collection_allowed_by_scope(&active_scope, &document.collection_id) {
                return Ok(document_scope_blocked_response(&document.collection_id));
            }
            if document.deleted_at.is_some() {
                return Ok(json!({
                    "blocked": true,
                    "reason": "document_deleted",
                    "documentId": document.id,
                    "message": "This document has been deleted."
                })
                .to_string());
            }
            let collection = load_document_collection_db(&db_path, &document.collection_id)?;
            if matches!(tool.kind, DocumentToolKind::ReadDocumentSummary) {
                input.mode = Some("summary".into());
            }
            let requested_mode = input.mode.clone().unwrap_or_else(|| "summary".into());
            if requested_mode == "full"
                && document_written_in_run(&tool.state, &tool.ctx.run_id, &document.id).await
            {
                input.mode = Some("summary".into());
            }
            let mode = input.mode.clone().unwrap_or_else(|| "summary".into());
            let default_max_chars = {
                let state = tool.state.lock().await;
                system_number(
                    &state.system_config,
                    "document.read.maxChars",
                    DOCUMENT_READ_DEFAULT_MAX_CHARS as f64,
                )
                .round()
                .clamp(200.0, 12000.0) as usize
            };
            let result = read_document_for_llm_db(&db_path, input, default_max_chars)?;
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                if matches!(tool.kind, DocumentToolKind::ReadDocumentSummary) {
                    "read_document_summary"
                } else {
                    "read_document"
                },
                "done",
                collection.as_ref(),
                Some(&document),
                Some(if requested_mode == "full" && mode == "summary" {
                    "已读取文档摘要；同一轮刚写入的文档不会再读取全文。".into()
                } else {
                    format!("已读取文档，模式：{mode}。")
                }),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(serde_json::to_string_pretty(&result).unwrap_or_else(|_| "{}".into()))
        }
        DocumentToolKind::CreateCollection => {
            if tool.source == "subagent" {
                let message = "Subagents cannot create document collections. Ask the main agent to choose or create one shared collection for the task and pass its collectionId before writing documents.";
                let activity = document_activity(
                    &tool.ctx,
                    &message_id,
                    &tool.source,
                    tool.subagent_run_id.clone(),
                    tool.subagent_name.clone(),
                    "create_collection",
                    "error",
                    None,
                    None,
                    Some(
                        "Blocked subagent collection creation to avoid duplicate collections."
                            .into(),
                    ),
                    Some(message.into()),
                );
                save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
                return Ok(serde_json::to_string_pretty(&json!({
                    "blocked": true,
                    "reason": "subagent_collection_creation_blocked",
                    "message": message
                }))
                .unwrap_or_else(|_| "{}".into()));
            }
            let input: DocumentCollectionPayload = serde_json::from_str(args)
                .map_err(|error| format!("Invalid collection payload: {error}"))?;
            let collection = save_document_collection_db(&db_path, input)?;
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                "create_collection",
                "done",
                Some(&collection),
                None,
                Some("已创建或更新文档合集。".into()),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(
                serde_json::to_string_pretty(&json!({ "collection": collection }))
                    .unwrap_or_else(|_| "{}".into()),
            )
        }
        DocumentToolKind::CreateDocument | DocumentToolKind::UpdateDocument => {
            let input: DocumentPayload = serde_json::from_str(args)
                .map_err(|error| format!("Invalid document payload: {error}"))?;
            if !collection_allowed_by_scope(&active_scope, &input.collection_id) {
                return Ok(document_scope_blocked_response(&input.collection_id));
            }
            if let Some(document_id) = input.id.as_deref() {
                if let Some(existing) = load_document_db(&db_path, document_id)? {
                    if !collection_allowed_by_scope(&active_scope, &existing.collection_id) {
                        return Ok(document_scope_blocked_response(&existing.collection_id));
                    }
                }
            }
            let action = if matches!(tool.kind, DocumentToolKind::UpdateDocument) {
                "update_document"
            } else {
                "create_document"
            };
            let document = save_library_document_db(&db_path, input, "manual", None)?;
            let collection = load_document_collection_db(&db_path, &document.collection_id)?;
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                action,
                "done",
                collection.as_ref(),
                Some(&document),
                Some(format!(
                    "已写入文档库，{}；正文不在对话卡片中展示。",
                    document_stats_detail(&db_path, &document)
                )),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(serde_json::to_string_pretty(&json!({
                "document": {
                    "id": document.id,
                    "collectionId": document.collection_id,
                    "title": document.title,
                    "summary": document.summary,
                    "updatedAt": document.updated_at,
                    "stats": document_stats_json(&db_path, &document)
                }
            }))
            .unwrap_or_else(|_| "{}".into()))
        }
        DocumentToolKind::PatchDocument => {
            let input: DocumentPatchPayload = serde_json::from_str(args)
                .map_err(|error| format!("Invalid document patch payload: {error}"))?;
            let existing = load_document_db(&db_path, &input.document_id)?
                .ok_or_else(|| "Document not found.".to_string())?;
            if !collection_allowed_by_scope(&active_scope, &existing.collection_id) {
                return Ok(document_scope_blocked_response(&existing.collection_id));
            }
            let (document, operation_count) = patch_library_document_db(&db_path, input)?;
            let collection = load_document_collection_db(&db_path, &document.collection_id)?;
            let mut stats = document_stats_json(&db_path, &document);
            if let Some(object) = stats.as_object_mut() {
                object.insert("patchOperations".into(), json!(operation_count));
            }
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                "patch_document",
                "done",
                collection.as_ref(),
                Some(&document),
                Some(format!(
                    "已应用 {operation_count} 个补丁操作，{}。",
                    document_stats_detail(&db_path, &document)
                )),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(serde_json::to_string_pretty(&json!({
                "document": {
                    "id": document.id,
                    "collectionId": document.collection_id,
                    "title": document.title,
                    "summary": document.summary,
                    "updatedAt": document.updated_at,
                    "patchOperations": operation_count,
                    "stats": stats
                }
            }))
            .unwrap_or_else(|_| "{}".into()))
        }
        DocumentToolKind::DeleteDocument => {
            let input: DocumentDeleteInput = serde_json::from_str(args)
                .map_err(|error| format!("Invalid document delete payload: {error}"))?;
            let document = load_document_db(&db_path, &input.document_id)?
                .ok_or_else(|| "Document not found.".to_string())?;
            if !collection_allowed_by_scope(&active_scope, &document.collection_id) {
                return Ok(document_scope_blocked_response(&document.collection_id));
            }
            let response = wait_for_option_confirmation(
                &tool.app,
                &tool.state,
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                ConfirmOptionsToolInput {
                    question: format!("确认删除文档「{}」？此操作不可撤销。", document.title),
                    options: vec![
                        OptionConfirmationChoice {
                            id: "delete".into(),
                            label: "删除".into(),
                            description: Some("永久删除该文档及索引。".into()),
                        },
                        OptionConfirmationChoice {
                            id: "cancel".into(),
                            label: "取消".into(),
                            description: Some("保留文档。".into()),
                        },
                    ],
                    allow_custom: Some(false),
                },
            )
            .await?;
            if response.cancelled || response.selected_option_id.as_deref() != Some("delete") {
                return Ok(json!({ "deleted": false, "reason": "cancelled_or_denied" }).to_string());
            }
            let deleted = delete_document_db(&db_path, &input.document_id)?;
            let collection = load_document_collection_db(&db_path, &document.collection_id)?;
            let activity = document_activity(
                &tool.ctx,
                &message_id,
                &tool.source,
                tool.subagent_run_id.clone(),
                tool.subagent_name.clone(),
                "delete_document",
                "done",
                collection.as_ref(),
                deleted.as_ref(),
                Some("已删除文档。".into()),
                None,
            );
            save_document_activity_update(&tool.app, &tool.state, &tool.ctx, activity).await?;
            Ok(json!({ "deleted": true, "documentId": input.document_id }).to_string())
        }
    }
}

fn normalize_subagent_task_id(input: Option<&str>, fallback: &str, index: usize) -> String {
    let candidate = input
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(fallback);
    let normalized = sanitize_tool_name(&candidate.trim().to_lowercase().replace(' ', "_"));
    if normalized.is_empty() {
        format!("task_{}", index + 1)
    } else {
        normalized
    }
}

fn normalize_subagent_kind(value: &str) -> &'static str {
    match value.trim().to_lowercase().as_str() {
        "planner" | "plan" | "planning" => "planner",
        "reviewer" | "review" | "critic" => "reviewer",
        "researcher" | "research" => "researcher",
        "worker" | "execute" | "executor" | "implementer" => "worker",
        _ => "agent",
    }
}

fn is_document_library_tool_name(name: &str) -> bool {
    matches!(
        name,
        "list_document_collections"
            | "search_documents"
            | "read_document_summary"
            | "read_document"
            | "create_document_collection"
            | "create_document"
            | "update_document"
            | "patch_document"
            | "delete_document"
    )
}

fn should_auto_continue_for_output_limit(
    output_tokens: u64,
    max_tokens: Option<u32>,
    token_margin: u64,
) -> bool {
    let Some(max_tokens) = max_tokens else {
        return false;
    };
    let max_tokens = u64::from(max_tokens);
    if max_tokens == 0 {
        return false;
    }
    output_tokens >= max_tokens.saturating_sub(token_margin)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AutoContinueDecision {
    should_continue: bool,
    reason: &'static str,
    token_limit_hit: bool,
    semantic_incomplete: bool,
    duplicate_tail: bool,
}

fn normalized_tail_fingerprint(text: &str) -> String {
    let tail = tail_chars(text, 600);
    tail.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn tail_chars(text: &str, max_chars: usize) -> String {
    let chars = text.chars().collect::<Vec<_>>();
    let start = chars.len().saturating_sub(max_chars);
    chars[start..].iter().collect()
}

fn trim_auto_continue_overlap(previous_tail: &str, delta: &str) -> String {
    if previous_tail.is_empty() || delta.is_empty() {
        return delta.to_string();
    }
    let previous_chars = previous_tail.chars().collect::<Vec<_>>();
    let delta_chars = delta.chars().collect::<Vec<_>>();
    let max_overlap = previous_chars.len().min(delta_chars.len()).min(300);
    for size in (3..=max_overlap).rev() {
        let previous_suffix = previous_chars[previous_chars.len() - size..]
            .iter()
            .collect::<String>();
        let delta_prefix = delta_chars[..size].iter().collect::<String>();
        if previous_suffix == delta_prefix {
            return delta_chars[size..].iter().collect();
        }
    }
    delta.to_string()
}

fn is_heading_only_line(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.starts_with('#') {
        return false;
    }
    let without_hashes = trimmed.trim_start_matches('#').trim();
    !without_hashes.is_empty() && without_hashes.chars().count() <= 80
}

fn is_list_marker_only(line: &str) -> bool {
    let trimmed = line.trim();
    if matches!(trimmed, "-" | "*" | "+" | "•") {
        return true;
    }
    let marker = trimmed.trim_end_matches('.');
    !marker.is_empty() && marker.chars().all(|ch| ch.is_ascii_digit())
}

fn response_looks_semantically_incomplete(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    if trimmed.matches("```").count() % 2 == 1 {
        return true;
    }

    if let Some(last_line) = trimmed.lines().rev().find(|line| !line.trim().is_empty()) {
        if is_heading_only_line(last_line) || is_list_marker_only(last_line) {
            return true;
        }
    }

    let Some(last_char) = trimmed.chars().last() else {
        return false;
    };
    matches!(
        last_char,
        ',' | '，'
            | '、'
            | ':'
            | '：'
            | ';'
            | '；'
            | '('
            | '（'
            | '['
            | '【'
            | '{'
            | '“'
            | '"'
            | '\''
            | '-'
            | '—'
    )
}

fn decide_auto_continue(
    output_tokens: u64,
    max_tokens: Option<u32>,
    token_margin: u64,
    response_text: &str,
    previous_tail_fingerprint: Option<&str>,
    auto_continue_count: u8,
    max_cycles: u8,
) -> AutoContinueDecision {
    let token_limit_hit =
        should_auto_continue_for_output_limit(output_tokens, max_tokens, token_margin);
    let semantic_incomplete = response_looks_semantically_incomplete(response_text);
    let current_tail_fingerprint = normalized_tail_fingerprint(response_text);
    let duplicate_tail = previous_tail_fingerprint
        .filter(|previous| !previous.is_empty() && !current_tail_fingerprint.is_empty())
        .is_some_and(|previous| previous == current_tail_fingerprint);
    let under_limit = auto_continue_count < max_cycles;
    let should_continue =
        under_limit && !duplicate_tail && (token_limit_hit || semantic_incomplete);
    let reason = if duplicate_tail {
        "duplicate_tail"
    } else if !under_limit {
        "max_cycles_reached"
    } else if token_limit_hit {
        "token_limit"
    } else if semantic_incomplete {
        "semantic_incomplete"
    } else {
        "complete"
    };

    AutoContinueDecision {
        should_continue,
        reason,
        token_limit_hit,
        semantic_incomplete,
        duplicate_tail,
    }
}

fn build_auto_continue_prompt(previous_text: &str, reason: &str) -> String {
    let tail = tail_chars(previous_text, 1500);
    format!(
        "继续完成上一条回复。\n\n续写原因：{reason}\n\n续写要求：\n- 从断点自然接着写，不要重复已经输出过的内容。\n- 不要解释这是续写，不要总结，不要缩写原任务。\n- 保持上一条回复的语言、格式、标题层级、编号和写作风格。\n- 如果上一条回复在代码块、列表、JSON、表格或章节中断，先从该结构的断点继续并保持结构闭合。\n- 如果原任务要求长文、作文、报告、方案、小说或文档，继续扩展实质内容，补足细节、论证、例子和过渡。\n\n上一条回复尾部锚点：\n<<<\n{tail}\n>>>"
    )
}

fn validate_subagent_tasks(tasks: &[DelegateSubagentTaskInput]) -> Result<Vec<String>, String> {
    if tasks.is_empty() {
        return Err("delegate_subagents requires at least one task.".into());
    }
    let mut ids = Vec::with_capacity(tasks.len());
    let mut seen = HashSet::new();
    for (index, task) in tasks.iter().enumerate() {
        if task.name.trim().is_empty()
            || task.kind.trim().is_empty()
            || task.role_prompt.trim().is_empty()
            || task.task.trim().is_empty()
        {
            return Err(format!(
                "Subagent task {} is missing name, kind, rolePrompt, or task.",
                index + 1
            ));
        }
        let task_id = normalize_subagent_task_id(task.id.as_deref(), &task.name, index);
        if !seen.insert(task_id.clone()) {
            return Err(format!("Duplicate subagent task id '{task_id}'."));
        }
        ids.push(task_id);
    }
    for task in tasks {
        for dependency in &task.depends_on {
            if !seen.contains(dependency) {
                return Err(format!(
                    "Subagent task depends on unknown id '{dependency}'."
                ));
            }
        }
    }

    let mut visiting = HashSet::new();
    let mut visited = HashSet::new();
    fn visit(
        id: &str,
        ids: &[String],
        tasks: &[DelegateSubagentTaskInput],
        visiting: &mut HashSet<String>,
        visited: &mut HashSet<String>,
    ) -> Result<(), String> {
        if visited.contains(id) {
            return Ok(());
        }
        if !visiting.insert(id.to_string()) {
            return Err(format!("Subagent dependency cycle includes '{id}'."));
        }
        let index = ids
            .iter()
            .position(|item| item == id)
            .ok_or_else(|| format!("Unknown subagent id '{id}'."))?;
        for dependency in &tasks[index].depends_on {
            visit(dependency, ids, tasks, visiting, visited)?;
        }
        visiting.remove(id);
        visited.insert(id.to_string());
        Ok(())
    }
    for task_id in &ids {
        visit(task_id, &ids, tasks, &mut visiting, &mut visited)?;
    }
    Ok(ids)
}

fn normalize_confirmation_options(
    options: Vec<OptionConfirmationChoice>,
) -> Vec<OptionConfirmationChoice> {
    let mut seen = HashSet::new();
    options
        .into_iter()
        .filter_map(|option| {
            let id = sanitize_tool_name(&option.id.trim().replace(' ', "_"));
            let label = option.label.trim().to_string();
            if id.is_empty() || label.is_empty() || !seen.insert(id.clone()) {
                return None;
            }
            Some(OptionConfirmationChoice {
                id,
                label,
                description: option
                    .description
                    .map(|value| value.trim().to_string())
                    .filter(|value| !value.is_empty()),
            })
        })
        .take(8)
        .collect()
}

async fn wait_for_option_confirmation(
    app: &AppHandle,
    state: &AppState,
    snapshot: &RunContextSnapshot,
    message_id: &str,
    source: &str,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    input: ConfirmOptionsToolInput,
) -> Result<OptionConfirmationResponse, String> {
    let question = input.question.trim().to_string();
    if question.is_empty() {
        return Err("confirm_options requires a question.".into());
    }
    let options = normalize_confirmation_options(input.options);
    if options.is_empty() {
        return Err("confirm_options requires at least one valid option.".into());
    }

    let confirmation_id = id("confirmation");
    let (sender, receiver) = oneshot::channel();
    let confirmation = OptionConfirmationEvent {
        confirmation_id: confirmation_id.clone(),
        run_id: snapshot.run_id.clone(),
        conversation_id: snapshot.conversation_id.clone(),
        message_id: message_id.to_string(),
        source: source.to_string(),
        subagent_run_id,
        subagent_name,
        question,
        options,
        allow_custom: input.allow_custom.unwrap_or(true),
        created_at: now(),
        selected_option_id: None,
        label: None,
        custom_value: None,
        cancelled: None,
        resolved_at: None,
    };

    {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        if state
            .runs
            .get(&snapshot.run_id)
            .is_some_and(|run| run.status == "cancelled")
        {
            return Ok(OptionConfirmationResponse {
                selected_option_id: None,
                label: None,
                custom_value: None,
                cancelled: true,
            });
        }
        state
            .option_confirmations_by_conversation_id
            .entry(snapshot.conversation_id.clone())
            .or_default()
            .push(confirmation.clone());
        state
            .option_confirmation_senders
            .insert(confirmation_id.clone(), sender);
        if !db_path.as_os_str().is_empty() {
            save_option_confirmation_db(&db_path, &confirmation)?;
        }
    }

    emit_run_event(
        app,
        AppRunEvent {
            event_type: "option_confirmation.requested".into(),
            conversation_id: snapshot.conversation_id.clone(),
            run_id: snapshot.run_id.clone(),
            message_id: Some(message_id.to_string()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: Some(confirmation.clone()),
            trace_node: None,
        },
    );
    upsert_confirmation_trace_node(app, state, &confirmation).await;

    let response = receiver
        .await
        .map_err(|_| "Option confirmation channel closed.".to_string())?;

    {
        let mut state = state.lock().await;
        state.option_confirmation_senders.remove(&confirmation_id);
        if let Some(items) = state
            .option_confirmations_by_conversation_id
            .get_mut(&snapshot.conversation_id)
        {
            items.retain(|item| item.confirmation_id != confirmation_id);
        }
    }

    let mut resolved_confirmation = confirmation.clone();
    resolved_confirmation.selected_option_id = response.selected_option_id.clone();
    resolved_confirmation.label = response.label.clone();
    resolved_confirmation.custom_value = response.custom_value.clone();
    resolved_confirmation.cancelled = Some(response.cancelled);
    resolved_confirmation.resolved_at = Some(now());
    {
        let state = state.lock().await;
        if !state.db_path.as_os_str().is_empty() {
            save_option_confirmation_db(&state.db_path, &resolved_confirmation)?;
        }
    }

    emit_run_event(
        app,
        AppRunEvent {
            event_type: "option_confirmation.resolved".into(),
            conversation_id: snapshot.conversation_id.clone(),
            run_id: snapshot.run_id.clone(),
            message_id: Some(message_id.to_string()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: Some(resolved_confirmation.clone()),
            trace_node: None,
        },
    );
    upsert_confirmation_trace_node(app, state, &resolved_confirmation).await;

    Ok(response)
}

async fn save_subagent_run_update(
    app: &AppHandle,
    state: &AppState,
    event_type: &str,
    run: &SubagentRun,
) -> Result<(), String> {
    let db_path = {
        let mut state = state.lock().await;
        let items = state
            .subagent_runs_by_conversation_id
            .entry(run.conversation_id.clone())
            .or_default();
        if let Some(existing) = items.iter_mut().find(|item| item.id == run.id) {
            *existing = run.clone();
        } else {
            items.push(run.clone());
        }
        state.db_path.clone()
    };
    upsert_subagent_run_db(&db_path, run)?;
    upsert_subagent_trace_node(app, state, run).await;
    emit_subagent_event(app, event_type, run);
    Ok(())
}

async fn save_document_activity_update(
    app: &AppHandle,
    state: &AppState,
    snapshot: &RunContextSnapshot,
    activity: DocumentActivity,
) -> Result<DocumentActivity, String> {
    let db_path = {
        let mut state = state.lock().await;
        state
            .document_activities_by_conversation_id
            .entry(snapshot.conversation_id.clone())
            .or_default()
            .push(activity.clone());
        state.db_path.clone()
    };
    if !db_path.as_os_str().is_empty() {
        save_document_activity_db(&db_path, &activity)?;
    }
    upsert_document_trace_node(app, state, snapshot, &activity).await;
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "document_activity.upserted".into(),
            conversation_id: snapshot.conversation_id.clone(),
            run_id: snapshot.run_id.clone(),
            message_id: Some(activity.message_id.clone().unwrap_or_default()),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: Some(activity.clone()),
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    Ok(activity)
}

async fn document_written_in_run(state: &AppState, run_id: &str, document_id: &str) -> bool {
    let state = state.lock().await;
    state
        .document_activities_by_conversation_id
        .values()
        .flatten()
        .any(|activity| {
            activity.run_id.as_deref() == Some(run_id)
                && activity.document_id.as_deref() == Some(document_id)
                && activity.status == "done"
                && matches!(
                    activity.action.as_str(),
                    "create_document" | "update_document" | "patch_document"
                )
        })
}

fn document_activity(
    snapshot: &RunContextSnapshot,
    message_id: &str,
    source: &str,
    subagent_run_id: Option<String>,
    subagent_name: Option<String>,
    action: &str,
    status: &str,
    collection: Option<&DocumentCollection>,
    document: Option<&LibraryDocument>,
    detail: Option<String>,
    error: Option<String>,
) -> DocumentActivity {
    let timestamp = now();
    DocumentActivity {
        id: id("doc_activity"),
        run_id: Some(snapshot.run_id.clone()),
        conversation_id: Some(snapshot.conversation_id.clone()),
        message_id: Some(message_id.to_string()),
        source: source.into(),
        subagent_run_id,
        subagent_name,
        action: action.into(),
        status: status.into(),
        collection_id: collection
            .map(|item| item.id.clone())
            .or_else(|| document.map(|item| item.collection_id.clone())),
        collection_name: collection.map(|item| item.name.clone()),
        document_id: document.map(|item| item.id.clone()),
        document_title: document.map(|item| item.title.clone()),
        document_created_at: document.map(|item| item.created_at.clone()),
        detail,
        error,
        created_at: timestamp.clone(),
        updated_at: timestamp,
    }
}

async fn run_subagent_batch_tool(
    tool: &SubagentRigTool,
    input: DelegateSubagentsInput,
) -> Result<String, String> {
    let task_ids = validate_subagent_tasks(&input.tasks)?;
    let timestamp = now();
    let batch_id = id("subagent_batch");
    let full_task_ids = task_ids
        .iter()
        .map(|task_id| (task_id.clone(), format!("{batch_id}__{task_id}")))
        .collect::<HashMap<_, _>>();
    let message_id = {
        let state = tool.state.lock().await;
        state
            .runs
            .get(&tool.ctx.run_id)
            .and_then(|run| run.current_assistant_message_id.clone())
            .unwrap_or_default()
    };
    let mut runs = input
        .tasks
        .iter()
        .enumerate()
        .map(|(index, task)| SubagentRun {
            id: full_task_ids
                .get(&task_ids[index])
                .cloned()
                .unwrap_or_else(|| format!("{batch_id}__{}", task_ids[index])),
            batch_id: batch_id.clone(),
            parent_run_id: tool.ctx.run_id.clone(),
            conversation_id: tool.ctx.conversation_id.clone(),
            message_id: message_id.clone(),
            name: task.name.trim().to_string(),
            kind: normalize_subagent_kind(&task.kind).into(),
            role_prompt: task.role_prompt.trim().to_string(),
            task: task.task.trim().to_string(),
            context_summary: task
                .context_summary
                .as_ref()
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()),
            tool_access: clamp_tool_access(
                task.tool_access.as_deref(),
                &tool.ctx.agent_tool_access,
            ),
            status: "queued".into(),
            depends_on: task
                .depends_on
                .iter()
                .filter_map(|dependency| full_task_ids.get(dependency).cloned())
                .collect(),
            result: None,
            error: None,
            created_at: timestamp.clone(),
            started_at: None,
            finished_at: None,
        })
        .collect::<Vec<_>>();

    for run in &runs {
        save_subagent_run_update(&tool.app, &tool.state, "subagent.created", run).await?;
    }
    let (subagent_max_turns, subagent_result_max_chars) = {
        let state = tool.state.lock().await;
        (
            system_number(
                &state.system_config,
                "subagent.maxTurns",
                SUBAGENT_MAX_TURNS as f64,
            )
            .round()
            .clamp(1.0, 200.0) as usize,
            system_number(
                &state.system_config,
                "persistence.subagentResultMaxChars",
                SUBAGENT_RESULT_PERSIST_MAX_CHARS as f64,
            )
            .round()
            .clamp(1000.0, 100000.0) as usize,
        )
    };

    let mut completed = HashSet::new();
    let mut failed = HashSet::new();
    loop {
        let active_run_status = {
            let state = tool.state.lock().await;
            state
                .runs
                .get(&tool.ctx.run_id)
                .map(|run| run.status.clone())
        };
        if matches!(active_run_status.as_deref(), Some("cancelled")) {
            for run in runs
                .iter_mut()
                .filter(|run| run.status == "queued" || run.status == "running")
            {
                run.status = "cancelled".into();
                run.error = Some("Parent run was cancelled.".into());
                run.finished_at = Some(now());
                save_subagent_run_update(&tool.app, &tool.state, "subagent.cancelled", run).await?;
            }
            break;
        }

        let mut progressed = false;
        let mut ready_indices = Vec::new();
        for index in 0..runs.len() {
            if runs[index].status != "queued" {
                continue;
            }
            if runs[index]
                .depends_on
                .iter()
                .any(|dependency| failed.contains(dependency))
            {
                runs[index].status = "error".into();
                runs[index].error = Some("Dependency failed.".into());
                runs[index].finished_at = Some(now());
                failed.insert(runs[index].id.clone());
                save_subagent_run_update(&tool.app, &tool.state, "subagent.error", &runs[index])
                    .await?;
                progressed = true;
                continue;
            }
            if !runs[index]
                .depends_on
                .iter()
                .all(|dependency| completed.contains(dependency))
            {
                continue;
            }

            progressed = true;
            ready_indices.push(index);
        }

        for index in &ready_indices {
            runs[*index].status = "running".into();
            runs[*index].started_at = Some(now());
            save_subagent_run_update(&tool.app, &tool.state, "subagent.started", &runs[*index])
                .await?;
        }

        let futures = ready_indices.iter().map(|index| {
            let index = *index;
            let dependency_results = runs
                .iter()
                .filter(|candidate| runs[index].depends_on.contains(&candidate.id))
                .map(|candidate| {
                    format!(
                        "- {} ({})\n{}",
                        candidate.name,
                        candidate.id,
                        candidate.result.clone().unwrap_or_else(|| candidate.error.clone().unwrap_or_default())
                    )
                })
                .collect::<Vec<_>>()
                .join("\n\n");

            let subagent_prompt_context = build_prompt_context(
                PromptMode::Subagent,
                &runs[index].tool_access,
                0,
                tool.option_confirmation_enabled,
                OrchestrationIntent::Simple,
                false,
            );
            let policy_preamble =
                build_system_prompt(tool.system_prompt.clone(), &subagent_prompt_context);
            let preamble = format!(
                "{policy_preamble}\n\n[subagent_assignment]\nYou only see the context below, not the full conversation. Do not reveal hidden chain-of-thought. Subagents do not call external MCP tools directly. If your task asks you to question the user, clarify requirements, ask for preferences, or choose before continuing, and confirm_options is available, call confirm_options yourself. Do not ask the main agent to ask the user. Do not return questions as your final result when they are meant for the user; use confirm_options and then continue from the selected or custom answer.\n\nSubagent role:\n{}\n\nTool access for this subagent is recorded as {}.",
                runs[index].role_prompt,
                runs[index].tool_access,
            );
            let task_prompt = format!(
                "Task:\n{}\n\nContext summary:\n{}\n\nDependency results:\n{}",
                runs[index].task,
                runs[index].context_summary.clone().unwrap_or_default(),
                dependency_results
            );
            let provider = tool.provider.clone();
            let api_key = tool.api_key.clone();
            let model_id = tool.ctx.model_id.clone();
            let temperature = tool.temperature;
            let max_tokens = tool.max_tokens;
            let disable_thinking = tool.disable_thinking
                || should_disable_thinking_for_provider_model(&provider, &model_id);
            let subagent_max_turns = subagent_max_turns;
            let app = tool.app.clone();
            let state = tool.state.clone();
            let ctx = tool.ctx.clone();
            let option_confirmation_enabled = tool.option_confirmation_enabled;
            let subagent_run_id = runs[index].id.clone();
            let subagent_name = runs[index].name.clone();
            let message_id = runs[index].message_id.clone();
            let subagent_tool_access = runs[index].tool_access.clone();
            async move {
                let client = match openai::CompletionsClient::builder()
                    .api_key(&api_key)
                    .base_url(&provider_base_url(&provider))
                    .build()
                {
                    Ok(client) => client,
                    Err(error) => {
                        return (
                            index,
                            Err(format!("Failed to initialize subagent client: {error}")),
                        );
                    }
                };
                let tool_server_handle = ToolServer::new().run();
                if option_confirmation_enabled {
                    if let Err(error) = tool_server_handle
                        .add_tool(OptionConfirmationRigTool {
                            app: app.clone(),
                            state: state.clone(),
                            ctx: ctx.clone(),
                            source: "subagent".into(),
                            subagent_run_id: Some(subagent_run_id.clone()),
                            subagent_name: Some(subagent_name.clone()),
                            message_id: message_id.clone(),
                            hook_state: None,
                        })
                        .await
                    {
                        return (
                            index,
                            Err(format!(
                                "Failed to register subagent option confirmation tool: {error}"
                            )),
                        );
                    }
                }
                let access = normalize_tool_access(&subagent_tool_access);
                if access == "readOnly" || access == "all" {
                    for kind in [
                        DocumentToolKind::ListCollections,
                        DocumentToolKind::SearchDocuments,
                        DocumentToolKind::ReadDocumentSummary,
                        DocumentToolKind::ReadDocument,
                    ] {
                        if let Err(error) = tool_server_handle
                            .add_tool(DocumentLibraryRigTool {
                                app: app.clone(),
                                state: state.clone(),
                                ctx: ctx.clone(),
                                message_id: message_id.clone(),
                                hook_state: None,
                                source: "subagent".into(),
                                subagent_run_id: Some(subagent_run_id.clone()),
                                subagent_name: Some(subagent_name.clone()),
                                kind,
                            })
                            .await
                        {
                            return (
                                index,
                                Err(format!("Failed to register subagent document tool: {error}")),
                            );
                        }
                    }
                }
                if access == "all" {
                    for kind in [
                        DocumentToolKind::CreateDocument,
                        DocumentToolKind::UpdateDocument,
                        DocumentToolKind::PatchDocument,
                        DocumentToolKind::DeleteDocument,
                    ] {
                        if let Err(error) = tool_server_handle
                            .add_tool(DocumentLibraryRigTool {
                                app: app.clone(),
                                state: state.clone(),
                                ctx: ctx.clone(),
                                message_id: message_id.clone(),
                                hook_state: None,
                                source: "subagent".into(),
                                subagent_run_id: Some(subagent_run_id.clone()),
                                subagent_name: Some(subagent_name.clone()),
                                kind,
                            })
                            .await
                        {
                            return (
                                index,
                                Err(format!("Failed to register subagent document tool: {error}")),
                            );
                        }
                    }
                }
                let mut builder = client
                    .agent(model_id)
                    .preamble(&preamble)
                    .temperature(temperature as f64)
                    .default_max_turns(subagent_max_turns);
                if let Some(max_tokens) = max_tokens {
                    builder = builder.max_tokens(max_tokens.min(4096) as u64);
                }
                if disable_thinking {
                    builder = builder.additional_params(json!({
                        "thinking": {
                            "type": "disabled",
                        },
                    }));
                }
                let agent = builder.tool_server_handle(tool_server_handle).build();
                let result = agent
                    .prompt(task_prompt)
                    .await
                    .map_err(|error| visible_subagent_error(&error.to_string()));
                (index, result)
            }
        });

        for (index, result) in join_all(futures).await {
            match result {
                Ok(result) => {
                    runs[index].status = "done".into();
                    runs[index].result =
                        Some(result.chars().take(subagent_result_max_chars).collect());
                    runs[index].finished_at = Some(now());
                    completed.insert(runs[index].id.clone());
                    save_subagent_run_update(
                        &tool.app,
                        &tool.state,
                        "subagent.finished",
                        &runs[index],
                    )
                    .await?;
                }
                Err(error) => {
                    runs[index].status = "error".into();
                    runs[index].error = Some(error);
                    runs[index].finished_at = Some(now());
                    failed.insert(runs[index].id.clone());
                    save_subagent_run_update(
                        &tool.app,
                        &tool.state,
                        "subagent.error",
                        &runs[index],
                    )
                    .await?;
                }
            }
        }

        if runs
            .iter()
            .all(|run| run.status != "queued" && run.status != "running")
        {
            break;
        }
        if !progressed {
            for run in runs.iter_mut().filter(|run| run.status == "queued") {
                run.status = "error".into();
                run.error = Some("Subagent dependency graph stalled.".into());
                run.finished_at = Some(now());
                failed.insert(run.id.clone());
                save_subagent_run_update(&tool.app, &tool.state, "subagent.error", run).await?;
            }
            break;
        }
    }

    let status = if runs.iter().any(|run| run.status == "error") {
        "error"
    } else if runs.iter().any(|run| run.status == "cancelled") {
        "cancelled"
    } else {
        "done"
    };
    let result = DelegateSubagentsResult {
        batch_id,
        status: status.into(),
        results: runs
            .into_iter()
            .map(|run| DelegateSubagentResultItem {
                id: run.id,
                name: run.name,
                status: run.status,
                depends_on: run.depends_on,
                result: run.result,
                error: run.error,
            })
            .collect(),
    };
    let encoded = serde_json::to_string_pretty(&result)
        .map_err(|error| format!("Failed to encode subagent results: {error}"))?;
    Ok(format!(
        "{encoded}\n\nYou must now provide a final user-facing summary. Include all successful subagent outputs. If any subagent failed, explicitly mention which ones failed and still synthesize the best available result from successful outputs instead of stopping without a final answer."
    ))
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
                    get_task_list_db(&db_path, &snapshot.conversation_id)
                        .ok()
                        .flatten()
                }
            });

        let base = existing.unwrap_or(TaskList {
            id: id("tasklist"),
            conversation_id: snapshot.conversation_id.clone(),
            message_id: None,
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
                    id: item.id.unwrap_or_else(|| {
                        existing_item
                            .map(|value| value.id.clone())
                            .unwrap_or_else(|| id("task"))
                    }),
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

        let message_id = base.message_id.clone().or_else(|| {
            state
                .runs
                .get(&snapshot.run_id)
                .and_then(|run| run.current_assistant_message_id.clone())
        });
        let mut task_list = TaskList {
            id: base.id.clone(),
            conversation_id: snapshot.conversation_id.clone(),
            message_id,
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
            message_id: task_list.message_id.clone(),
            tool_call_id: None,
            delta: None,
            message: None,
            run: None,
            tool_call: None,
            task_list: Some(task_list.clone()),
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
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
        prompt: &RigMessage,
        history: &[RigMessage],
    ) -> impl Future<Output = HookAction> + Send {
        let hook = self.clone();
        let prompt_preview = preview(&format!("{prompt:?}"), 4_000);
        let history_length = history.len();
        let estimated_turn_input_tokens =
            history.iter().map(estimate_rig_wire_message_tokens).fold(
                estimate_rig_wire_message_tokens(prompt),
                u32::saturating_add,
            );
        async move {
            if estimated_turn_input_tokens >= hook.context_input_budget {
                write_app_debug_log(
                    &hook.app,
                    "model.turn.context_over_budget",
                    json!({
                        "conversationId": &hook.ctx.conversation_id,
                        "conversationTitle": &hook.ctx.conversation_title,
                        "runId": &hook.ctx.run_id,
                        "modelId": &hook.ctx.model_id,
                        "estimatedTurnInputTokens": estimated_turn_input_tokens,
                        "inputBudget": hook.context_input_budget,
                        "historyLength": history_length,
                    }),
                );
            }
            {
                let state = hook.hook_state.lock().await;
                if state.current_model_trace_node_id.is_some() {
                    return HookAction::cont();
                }
            }
            let (node_id, sequence, started_at, message_id) = {
                let mut state = hook.hook_state.lock().await;
                state.model_call_sequence = state.model_call_sequence.saturating_add(1);
                let sequence = state.model_call_sequence;
                let node_id = trace_model_call_id(&hook.ctx.run_id, sequence);
                let started_at = now();
                state.current_model_trace_node_id = Some(node_id.clone());
                state.current_model_started_at = Some(started_at.clone());
                (
                    node_id,
                    sequence,
                    started_at,
                    state.current_assistant_message_id.clone(),
                )
            };
            write_app_debug_log(
                &hook.app,
                "trace_node.model.hook",
                json!({
                    "id": &node_id,
                    "parentId": trace_run_id(&hook.ctx.run_id),
                    "conversationId": &hook.ctx.conversation_id,
                    "runId": &hook.ctx.run_id,
                    "messageId": &message_id,
                    "modelId": &hook.ctx.model_id,
                    "sequence": sequence,
                }),
            );
            upsert_trace_node(
                &hook.app,
                &hook.state,
                new_trace_node(
                    node_id,
                    Some(trace_run_id(&hook.ctx.run_id)),
                    hook.ctx.conversation_id.clone(),
                    Some(hook.ctx.run_id.clone()),
                    Some(message_id),
                    Some(hook.ctx.model_id.clone()),
                    "model",
                    format!("{} #{}", hook.ctx.model_id, sequence),
                    "running",
                    Some(json!({
                        "prompt": prompt_preview,
                        "historyLength": history_length,
                        "estimatedTurnInputTokens": estimated_turn_input_tokens,
                        "inputBudget": hook.context_input_budget,
                    })),
                    None,
                    None,
                    Some(json!({
                        "providerId": &hook.ctx.provider_id,
                        "modelId": &hook.ctx.model_id,
                        "modelCallSequence": sequence,
                        "quickPanelMcpEnabled": hook.ctx.option_confirmation_enabled,
                        "orchestrationIntent": format!("{:?}", hook.ctx.orchestration_intent),
                        "recoveringFromMaxTurns": hook.ctx.recovering_from_max_turns,
                    })),
                    started_at,
                    None,
                ),
            )
            .await;
            HookAction::cont()
        }
    }

    fn on_text_delta(
        &self,
        text_delta: &str,
        _aggregated_text: &str,
    ) -> impl Future<Output = HookAction> + Send {
        let hook = self.clone();
        let delta = text_delta.to_string();
        async move {
            let (message_id, delta) = {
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
                let delta = if let Some(anchor) = state.auto_continue_tail_anchor.take() {
                    trim_auto_continue_overlap(&anchor, &delta)
                } else {
                    delta
                };
                (state.current_assistant_message_id.clone(), delta)
            };
            if delta.is_empty() {
                return HookAction::cont();
            }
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
            finish_current_model_trace_node(
                &hook.app,
                &hook.state,
                &hook.ctx,
                &hook.hook_state,
                "done",
                Some(json!({
                    "stoppedForToolCall": true,
                    "toolName": &tool_name,
                })),
                None,
            )
            .await;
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

            let (message_id, needs_close, has_text) = {
                let state = hook.hook_state.lock().await;
                (
                    state.current_assistant_message_id.clone(),
                    !state.current_turn_closed_for_tools,
                    state.current_assistant_has_text,
                )
            };
            let ctx = run_context_from_snapshot(&hook.ctx, message_id.clone());

            if tool_name == "update_task_list"
                || tool_name == "delegate_subagents"
                || tool_name == "confirm_options"
                || is_document_library_tool_name(&tool_name)
            {
                if needs_close {
                    if !has_text {
                        let fallback = if tool_name == "delegate_subagents" {
                            "我先拆分给 runtime subagents 并行处理。"
                        } else if tool_name == "confirm_options" {
                            "我需要你先确认一个选项。"
                        } else if is_document_library_tool_name(&tool_name) {
                            "我先处理文档库。"
                        } else {
                            "我先更新当前任务清单。"
                        };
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
                        if let Err(error) =
                            mark_message_tool_intro(&hook.app, &hook.state, &ctx).await
                        {
                            return ToolCallHookAction::terminate(error);
                        }
                    }
                    if let Err(error) = mark_assistant_turn_done(&hook.app, &hook.state, &ctx).await
                    {
                        return ToolCallHookAction::terminate(error);
                    }
                    if let Err(error) =
                        mark_message_turn_boundary(&hook.app, &hook.state, &ctx).await
                    {
                        return ToolCallHookAction::terminate(error);
                    }
                    let mut state = hook.hook_state.lock().await;
                    state.current_assistant_has_text = true;
                    state.current_turn_closed_for_tools = true;
                    state.needs_followup_message = true;
                }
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

    fn on_stream_completion_response_finish(
        &self,
        _prompt: &RigMessage,
        _response: &<M as CompletionModel>::StreamingResponse,
    ) -> impl Future<Output = HookAction> + Send {
        let hook = self.clone();
        async move {
            finish_current_model_trace_node(
                &hook.app,
                &hook.state,
                &hook.ctx,
                &hook.hook_state,
                "done",
                Some(json!({ "streamFinished": true })),
                None,
            )
            .await;
            HookAction::cont()
        }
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
            tool_call: Some(next_tool_call.clone()),
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    upsert_tool_trace_node(app, state, &next_tool_call).await;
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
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
            turn_boundary: false,
            tool_intro: false,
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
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
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    Ok(())
}

async fn mark_message_turn_boundary(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContext,
) -> Result<(), String> {
    let updated_message = {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let Some(messages) = state.messages.get_mut(&ctx.conversation_id) else {
            return Ok(());
        };
        let Some(message) = messages
            .iter_mut()
            .find(|message| message.id == ctx.assistant_message_id)
        else {
            return Ok(());
        };
        if message.turn_boundary {
            return Ok(());
        }
        message.turn_boundary = true;
        let updated = message.clone();
        if !db_path.as_os_str().is_empty() {
            insert_message_db(&db_path, &updated)?;
        }
        updated
    };
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "message.updated".into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(updated_message.id.clone()),
            tool_call_id: None,
            delta: None,
            message: Some(updated_message),
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    Ok(())
}

async fn mark_message_tool_intro(
    app: &AppHandle,
    state: &AppState,
    ctx: &RunContext,
) -> Result<(), String> {
    let updated_message = {
        let mut state = state.lock().await;
        let db_path = state.db_path.clone();
        let Some(messages) = state.messages.get_mut(&ctx.conversation_id) else {
            return Ok(());
        };
        let Some(message) = messages
            .iter_mut()
            .find(|message| message.id == ctx.assistant_message_id)
        else {
            return Ok(());
        };
        if message.tool_intro {
            return Ok(());
        }
        message.tool_intro = true;
        let updated = message.clone();
        if !db_path.as_os_str().is_empty() {
            insert_message_db(&db_path, &updated)?;
        }
        updated
    };
    emit_run_event(
        app,
        AppRunEvent {
            event_type: "message.updated".into(),
            conversation_id: ctx.conversation_id.clone(),
            run_id: ctx.run_id.clone(),
            message_id: Some(updated_message.id.clone()),
            tool_call_id: None,
            delta: None,
            message: Some(updated_message),
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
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
                    subagent_run: None,
                    document_activity: None,
                    approval: None,
                    option_confirmation: None,
                    trace_node: None,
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
            subagent_run: None,
            document_activity: None,
            approval: Some(approval),
            option_confirmation: None,
            trace_node: None,
        },
    );

    let approval_timeout_secs = {
        let state = state.lock().await;
        system_number(
            &state.system_config,
            "approval.timeoutSecs",
            APPROVAL_WAIT_TIMEOUT_SECS as f64,
        )
        .round()
        .clamp(10.0, 3600.0) as u64
    };
    let approved = tokio::time::timeout(Duration::from_secs(approval_timeout_secs), receiver)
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
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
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
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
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
    model_params: ResolvedModelParams,
    model_capabilities: ResolvedModelCapabilities,
    agent_tool_access: String,
    prompt: String,
    recovering_from_max_turns: bool,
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

    let orchestration_intent = infer_orchestration_intent(&prompt, quick_panel_mcp_enabled);
    let snapshot = RunContextSnapshot {
        run_id: run_id.clone(),
        conversation_id: conversation_id.clone(),
        provider_id: provider.id.clone(),
        model_id: model_id.clone(),
        conversation_title,
        agent_tool_access,
        option_confirmation_enabled: quick_panel_mcp_enabled.is_none(),
        orchestration_intent,
        recovering_from_max_turns,
    };
    let tool_server_handle = ToolServer::new().run();
    let mut mcp_tools = collect_enabled_mcp_tools(&state, quick_panel_mcp_enabled).await;
    match normalize_tool_access(&snapshot.agent_tool_access) {
        "none" => mcp_tools.clear(),
        "readOnly" => mcp_tools.retain(|tool| tool.summary.read_only_hint.unwrap_or(false)),
        _ => {}
    }
    let effective_temperature = model_params.temperature;
    let max_tokens = model_params
        .max_tokens
        .or(model_capabilities.max_completion_tokens)
        .map(|value| value.min(model_capabilities.reserved_output_tokens));
    let disable_thinking = model_params.disable_thinking;
    let hook_state = Arc::new(Mutex::new(RigHookState {
        current_assistant_message_id: message_id.clone(),
        ..RigHookState::default()
    }));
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
            "effectiveTemperature": effective_temperature,
            "topP": model_params.top_p,
            "disableThinking": disable_thinking,
            "orchestrationIntent": format!("{:?}", snapshot.orchestration_intent),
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
    if normalize_tool_access(&snapshot.agent_tool_access) == "all" {
        tool_server_handle
            .add_tool(TaskListRigTool {
                app: app.clone(),
                state: state.clone(),
                ctx: snapshot.clone(),
            })
            .await
            .map_err(|error| format!("Failed to register TaskList tool with Rig: {error}"))?;
    }
    if snapshot.option_confirmation_enabled {
        tool_server_handle
            .add_tool(OptionConfirmationRigTool {
                app: app.clone(),
                state: state.clone(),
                ctx: snapshot.clone(),
                source: "main".into(),
                subagent_run_id: None,
                subagent_name: None,
                message_id: message_id.clone(),
                hook_state: Some(hook_state.clone()),
            })
            .await
            .map_err(|error| {
                format!("Failed to register option confirmation tool with Rig: {error}")
            })?;
    }
    let access = normalize_tool_access(&snapshot.agent_tool_access);
    if access == "readOnly" || access == "all" {
        for kind in [
            DocumentToolKind::ListCollections,
            DocumentToolKind::SearchDocuments,
            DocumentToolKind::ReadDocumentSummary,
            DocumentToolKind::ReadDocument,
        ] {
            tool_server_handle
                .add_tool(DocumentLibraryRigTool {
                    app: app.clone(),
                    state: state.clone(),
                    ctx: snapshot.clone(),
                    message_id: message_id.clone(),
                    hook_state: Some(hook_state.clone()),
                    source: "main".into(),
                    subagent_run_id: None,
                    subagent_name: None,
                    kind,
                })
                .await
                .map_err(|error| {
                    format!("Failed to register document library tool with Rig: {error}")
                })?;
        }
    }
    if access == "all" {
        for kind in [
            DocumentToolKind::CreateCollection,
            DocumentToolKind::CreateDocument,
            DocumentToolKind::UpdateDocument,
            DocumentToolKind::PatchDocument,
            DocumentToolKind::DeleteDocument,
        ] {
            tool_server_handle
                .add_tool(DocumentLibraryRigTool {
                    app: app.clone(),
                    state: state.clone(),
                    ctx: snapshot.clone(),
                    message_id: message_id.clone(),
                    hook_state: Some(hook_state.clone()),
                    source: "main".into(),
                    subagent_run_id: None,
                    subagent_name: None,
                    kind,
                })
                .await
                .map_err(|error| {
                    format!("Failed to register document library tool with Rig: {error}")
                })?;
        }
    }
    if access == "all" {
        tool_server_handle
            .add_tool(SubagentRigTool {
                app: app.clone(),
                state: state.clone(),
                ctx: snapshot.clone(),
                provider: provider.clone(),
                api_key: api_key.clone(),
                system_prompt: system_prompt.clone(),
                temperature: effective_temperature,
                max_tokens,
                disable_thinking,
                option_confirmation_enabled: snapshot.option_confirmation_enabled,
            })
            .await
            .map_err(|error| format!("Failed to register subagent tool with Rig: {error}"))?;
    }
    let mcp_tool_count = mcp_tools.len();
    let hook = RigRunHook {
        app: app.clone(),
        state: state.clone(),
        ctx: snapshot.clone(),
        hook_state: hook_state.clone(),
        tools: mcp_tools,
        context_input_budget: model_capabilities
            .context_length
            .saturating_sub(model_capabilities.reserved_output_tokens)
            .saturating_sub(model_capabilities.reserved_compression_tokens)
            .max(1024),
    };

    let prompt_mode = if quick_panel_mcp_enabled.is_some() {
        PromptMode::Quick
    } else {
        PromptMode::Main
    };
    let prompt_context = build_prompt_context(
        prompt_mode,
        &snapshot.agent_tool_access,
        mcp_tool_count,
        snapshot.option_confirmation_enabled,
        snapshot.orchestration_intent,
        snapshot.recovering_from_max_turns,
    );
    let preamble = build_system_prompt(system_prompt, &prompt_context);
    let system_config = { state.lock().await.system_config.clone() };
    let max_turns = match snapshot.orchestration_intent {
        OrchestrationIntent::Complex => system_number(
            &system_config,
            "agent.maxTurns.complex",
            COMPLEX_AGENT_MAX_TURNS as f64,
        )
        .round()
        .clamp(1.0, 300.0) as usize,
        OrchestrationIntent::Simple | OrchestrationIntent::Quick => system_number(
            &system_config,
            "agent.maxTurns.normal",
            DEFAULT_AGENT_MAX_TURNS as f64,
        )
        .round()
        .clamp(1.0, 200.0)
            as usize,
    };
    let mut builder = client
        .agent(model_id.clone())
        .preamble(&preamble)
        .temperature(effective_temperature as f64)
        .default_max_turns(max_turns);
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

    let source_history = history
        .into_iter()
        .filter(|message| message.run_id.as_deref() != Some(run_id.as_str()))
        .filter(|message| {
            matches!(message.role.as_str(), "user" | "assistant")
                || is_context_compaction_message(message)
        })
        .filter(|message| !message.content.trim().is_empty())
        .collect::<Vec<_>>();
    let latest_real_input_tokens =
        latest_real_input_tokens_for_conversation(&state, &conversation_id).await;
    let (compacted_history, compaction_summary, input_budget, estimated_input_tokens) =
        compact_history_for_context(
            source_history,
            &preamble,
            &prompt,
            &model_capabilities,
            latest_real_input_tokens,
        );
    if let Some(summary) = compaction_summary {
        let compaction_message = {
            let mut state = state.lock().await;
            let db_path = state.db_path.clone();
            let sequence = if db_path.as_os_str().is_empty() {
                state
                    .messages
                    .get(&conversation_id)
                    .map(|messages| messages.len() as i64 + 1)
                    .unwrap_or(1)
            } else {
                next_message_sequence_db(&db_path, &conversation_id)?
            };
            let message = Message {
                id: id("msg"),
                conversation_id: conversation_id.clone(),
                run_id: Some(run_id.clone()),
                sequence,
                role: "internal".into(),
                content: summary,
                status: "done".into(),
                provider_id: provider.id.clone(),
                model_id: model_id.clone(),
                token_usage: None,
                error: None,
                turn_boundary: true,
                tool_intro: false,
            };
            state
                .messages
                .entry(conversation_id.clone())
                .or_default()
                .push(message.clone());
            if !db_path.as_os_str().is_empty() {
                insert_message_db(&db_path, &message)?;
            }
            message
        };
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "message.created".into(),
                conversation_id: conversation_id.clone(),
                run_id: run_id.clone(),
                message_id: Some(compaction_message.id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(compaction_message),
                run: None,
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
    }
    let mut rig_history = compacted_history
        .into_iter()
        .map(|message| {
            if message.role == "assistant" || is_context_compaction_message(&message) {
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
            "estimatedInputTokens": estimated_input_tokens,
            "inputBudget": input_budget,
            "contextLength": model_capabilities.context_length,
            "reservedOutputTokens": model_capabilities.reserved_output_tokens,
            "reservedCompressionTokens": model_capabilities.reserved_compression_tokens,
            "latestRealInputTokens": latest_real_input_tokens,
            "effectiveTemperature": effective_temperature,
            "topP": model_params.top_p,
            "disableThinking": disable_thinking,
            "maxTurns": max_turns,
        }),
    );

    let mut token_usage = 0_u32;
    let mut final_message_id = message_id.clone();
    let mut next_prompt = prompt;
    let mut auto_continue_count = 0_u8;
    let auto_continue_max_cycles = system_number(
        &system_config,
        "generation.autoContinueMaxCycles",
        AUTO_CONTINUE_MAX_CYCLES as f64,
    )
    .round()
    .clamp(0.0, 20.0) as u8;
    let mut previous_auto_continue_tail: Option<String> = None;
    loop {
        let (
            model_trace_node_id,
            model_trace_sequence,
            model_trace_started_at,
            model_trace_message_id,
        ) = {
            let mut state = hook_state.lock().await;
            if let (Some(node_id), Some(started_at)) = (
                state.current_model_trace_node_id.clone(),
                state.current_model_started_at.clone(),
            ) {
                (
                    node_id,
                    state.model_call_sequence,
                    started_at,
                    state.current_assistant_message_id.clone(),
                )
            } else {
                state.model_call_sequence = state.model_call_sequence.saturating_add(1);
                let sequence = state.model_call_sequence;
                let node_id = trace_model_call_id(&snapshot.run_id, sequence);
                let started_at = now();
                state.current_model_trace_node_id = Some(node_id.clone());
                state.current_model_started_at = Some(started_at.clone());
                (
                    node_id,
                    sequence,
                    started_at,
                    state.current_assistant_message_id.clone(),
                )
            }
        };
        write_app_debug_log(
            &app,
            "trace_node.model.opening",
            json!({
                "id": &model_trace_node_id,
                "parentId": trace_run_id(&snapshot.run_id),
                "conversationId": &snapshot.conversation_id,
                "runId": &snapshot.run_id,
                "messageId": &model_trace_message_id,
                "modelId": &model_id,
                "sequence": model_trace_sequence,
                "autoContinueCount": auto_continue_count,
            }),
        );
        upsert_trace_node(
            &app,
            &state,
            new_trace_node(
                model_trace_node_id,
                Some(trace_run_id(&snapshot.run_id)),
                snapshot.conversation_id.clone(),
                Some(snapshot.run_id.clone()),
                Some(model_trace_message_id.clone()),
                Some(model_id.clone()),
                "model",
                format!("{} #{}", model_id, model_trace_sequence),
                "running",
                Some(json!({
                    "prompt": preview(&next_prompt, 4_000),
                    "historyLength": rig_history.len(),
                    "maxTurns": max_turns,
                    "maxTokens": max_tokens,
                    "temperature": effective_temperature,
                    "autoContinueCount": auto_continue_count,
                })),
                None,
                None,
                Some(json!({
                    "providerId": &provider.id,
                    "providerLabel": &provider.label,
                    "modelId": &model_id,
                    "modelCallSequence": model_trace_sequence,
                    "quickPanelMcpEnabled": quick_panel_mcp_enabled,
                    "orchestrationIntent": format!("{:?}", snapshot.orchestration_intent),
                    "recoveringFromMaxTurns": snapshot.recovering_from_max_turns,
                    "mcpToolCount": mcp_tool_count,
                })),
                model_trace_started_at,
                None,
            ),
        )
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
                "autoContinueCount": auto_continue_count,
            }),
        );
        let mut stream = agent
            .stream_chat(RigMessage::user(next_prompt.clone()), rig_history.clone())
            .multi_turn(max_turns)
            .await;
        let mut cycle_output_tokens = 0_u64;
        let mut cycle_response_text = String::new();
        let mut cycle_history: Option<Vec<RigMessage>> = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(MultiTurnStreamItem::<
                    openai::completion::streaming::StreamingCompletionResponse,
                >::FinalResponse(response)) => {
                    let usage = response.usage();
                    token_usage = token_usage.saturating_add(usage.total_tokens as u32);
                    cycle_output_tokens = usage.output_tokens;
                    cycle_response_text = response.response().to_string();
                    cycle_history = response.history().map(|items| items.to_vec());
                    let usage_event = UsageEvent {
                        id: id("usage"),
                        run_id: snapshot.run_id.clone(),
                        conversation_id: snapshot.conversation_id.clone(),
                        message_id: Some(model_trace_message_id.clone()),
                        provider_id: provider.id.clone(),
                        model_id: model_id.clone(),
                        input_tokens: Some(usage.input_tokens),
                        output_tokens: Some(usage.output_tokens),
                        total_tokens: Some(usage.total_tokens),
                        reasoning_tokens: None,
                        cache_read_tokens: None,
                        cache_write_tokens: None,
                        cost_usd: None,
                        missing_usage: false,
                        created_at: now(),
                    };
                    let usage_trace = usage_event_trace_json(&usage_event);
                    record_usage_event(&app, &state, usage_event).await;
                    finish_current_model_trace_node(
                        &app,
                        &state,
                        &snapshot,
                        &hook_state,
                        "done",
                        Some(json!({
                            "streamFinished": true,
                            "content": preview(&cycle_response_text, 100),
                            "usage": usage_trace,
                            "stopInfo": {
                                "source": "rig_chat_completions",
                                "reason": null,
                            },
                        })),
                        None,
                    )
                    .await;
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
                            "tokenUsage": usage.total_tokens,
                            "outputTokens": usage.output_tokens,
                            "autoContinueCount": auto_continue_count,
                            "autoContinueMaxCycles": auto_continue_max_cycles,
                        }),
                    );
                }
                Ok(_) => {}
                Err(error) => {
                    let error = format!("Rig agent stream failed: {error}");
                    finish_current_model_trace_node(
                        &app,
                        &state,
                        &snapshot,
                        &hook_state,
                        "error",
                        None,
                        Some(error.clone()),
                    )
                    .await;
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
        if let Some(history) = cycle_history {
            rig_history = history;
        } else {
            rig_history.push(RigMessage::user(next_prompt.clone()));
            if !cycle_response_text.trim().is_empty() {
                rig_history.push(RigMessage::assistant(cycle_response_text.clone()));
            }
        }
        {
            let state = state.lock().await;
            if let Some(run) = state.runs.get(&run_id) {
                if let Some(message_id) = &run.current_assistant_message_id {
                    final_message_id = message_id.clone();
                }
            }
        }
        let auto_continue_margin = system_number(
            &system_config,
            "generation.autoContinueTokenMargin",
            AUTO_CONTINUE_TOKEN_MARGIN as f64,
        )
        .round()
        .clamp(1.0, 2048.0) as u64;
        let auto_continue_decision = decide_auto_continue(
            cycle_output_tokens,
            max_tokens,
            auto_continue_margin,
            &cycle_response_text,
            previous_auto_continue_tail.as_deref(),
            auto_continue_count,
            auto_continue_max_cycles,
        );
        write_app_debug_log(
            &app,
            "model.auto_continue.decision",
            json!({
                "conversationId": &snapshot.conversation_id,
                "conversationTitle": &snapshot.conversation_title,
                "runId": &snapshot.run_id,
                "providerId": &provider.id,
                "providerLabel": &provider.label,
                "modelId": &model_id,
                "outputTokens": cycle_output_tokens,
                "maxTokens": max_tokens,
                "tokenMargin": auto_continue_margin,
                "autoContinueCount": auto_continue_count,
                "autoContinueMaxCycles": auto_continue_max_cycles,
                "decision": &auto_continue_decision,
            }),
        );
        if auto_continue_decision.should_continue {
            {
                let mut state = hook_state.lock().await;
                state.auto_continue_tail_anchor = Some(tail_chars(&cycle_response_text, 1500));
                state.current_assistant_has_text = true;
                state.current_turn_closed_for_tools = false;
                state.needs_followup_message = false;
            }
            previous_auto_continue_tail = Some(normalized_tail_fingerprint(&cycle_response_text));
            auto_continue_count += 1;
            next_prompt =
                build_auto_continue_prompt(&cycle_response_text, auto_continue_decision.reason);
            continue;
        }
        break;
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
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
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
    for updated_message in &updated_messages {
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "message.updated".into(),
                conversation_id: conversation_id.clone(),
                run_id: run_id.clone(),
                message_id: Some(updated_message.id.clone()),
                tool_call_id: None,
                delta: None,
                message: Some(updated_message.clone()),
                run: None,
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
    }
    if let Some(run) = updated_run {
        let run_for_trace = run.clone();
        let usage_trace = run_usage_trace_summary(&state, &run_id, &conversation_id).await;
        let output_preview = updated_messages
            .iter()
            .rev()
            .find(|message| message.id == message_id)
            .or_else(|| updated_messages.last())
            .map(|message| preview(&message.content, 100));
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "run.finished".into(),
                conversation_id,
                run_id,
                message_id: Some(message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run),
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
        upsert_run_trace_node(
            &app,
            &state,
            &run_for_trace,
            None,
            Some(json!({
                "messageId": message_id,
                "tokenUsage": token_usage,
                "content": output_preview,
                "usage": usage_trace,
            })),
        )
        .await;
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
    let mut target_message_id = message_id.clone();
    let visible_error = visible_run_error(&error);
    let mut trace_error_metadata = None;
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
            target_message_id = state
                .runs
                .get(&run_id)
                .and_then(|run| run.current_assistant_message_id.clone())
                .unwrap_or_else(|| message_id.clone());
            let conversation = state
                .conversations
                .iter()
                .find(|item| item.id == conversation_id);
            let provider = conversation.and_then(|conversation| {
                state
                    .providers
                    .iter()
                    .find(|provider| provider.id == conversation.provider_id)
            });
            trace_error_metadata = Some(model_service_error_diagnostics(
                &error,
                provider,
                conversation.map(|conversation| conversation.model_id.as_str()),
            ));
            if let Some(messages) = state.messages.get_mut(&conversation_id) {
                if let Some(message) = messages
                    .iter_mut()
                    .find(|item| item.id == target_message_id)
                {
                    message.status = "error".into();
                    if message.content.trim().is_empty() || message.tool_intro {
                        message.content = visible_error.clone();
                    }
                    message.tool_intro = false;
                    message.error = Some(visible_error.clone());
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
                    "messageId": &target_message_id,
                    "initialMessageId": &message_id,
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
            message_id: Some(target_message_id.clone()),
            tool_call_id: None,
            delta: None,
            message: updated_message,
            run: None,
            tool_call: None,
            task_list: None,
            subagent_run: None,
            document_activity: None,
            approval: None,
            option_confirmation: None,
            trace_node: None,
        },
    );
    if let Some(run) = updated_run {
        let run_for_trace = run.clone();
        emit_run_event(
            &app,
            AppRunEvent {
                event_type: "run.finished".into(),
                conversation_id: conversation_id.clone(),
                run_id: run_id.clone(),
                message_id: Some(target_message_id.clone()),
                tool_call_id: None,
                delta: None,
                message: None,
                run: Some(run),
                tool_call: None,
                task_list: None,
                subagent_run: None,
                document_activity: None,
                approval: None,
                option_confirmation: None,
                trace_node: None,
            },
        );
        upsert_trace_node(
            &app,
            &state,
            new_trace_node(
                trace_model_id(&run_id),
                Some(trace_run_id(&run_id)),
                conversation_id.clone(),
                Some(run_id.clone()),
                Some(target_message_id.clone()),
                None,
                "model",
                "Model".into(),
                "error",
                None,
                None,
                Some(error.clone()),
                trace_error_metadata,
                run_for_trace.created_at.clone(),
                Some(run_for_trace.updated_at.clone()),
            ),
        )
        .await;
        upsert_run_trace_node(&app, &state, &run_for_trace, None, None).await;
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
async fn option_confirmation_respond(
    payload: OptionConfirmationRespondPayload,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let mut state = state.lock().await;
    let confirmation = state
        .option_confirmations_by_conversation_id
        .values()
        .flat_map(|items| items.iter())
        .find(|item| item.confirmation_id == payload.confirmation_id)
        .cloned()
        .ok_or_else(|| "Option confirmation request not found or already resolved".to_string())?;
    let selected_option = payload.selected_option_id.as_ref().and_then(|selected_id| {
        confirmation
            .options
            .iter()
            .find(|option| &option.id == selected_id)
    });
    let custom_value = payload
        .custom_value
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    if !payload.cancelled && selected_option.is_none() && custom_value.is_none() {
        return Err("Select an option or enter a custom response.".into());
    }
    if custom_value.is_some() && !confirmation.allow_custom {
        return Err("Custom response is not allowed for this confirmation.".into());
    }
    let response_label = selected_option.map(|option| option.label.clone());
    let sender = state
        .option_confirmation_senders
        .remove(&payload.confirmation_id)
        .ok_or_else(|| "Option confirmation request not found or already resolved".to_string())?;
    if let Some(items) = state
        .option_confirmations_by_conversation_id
        .get_mut(&confirmation.conversation_id)
    {
        items.retain(|item| item.confirmation_id != payload.confirmation_id);
    }
    sender
        .send(OptionConfirmationResponse {
            selected_option_id: selected_option.map(|option| option.id.clone()),
            label: response_label,
            custom_value,
            cancelled: payload.cancelled,
        })
        .map_err(|_| "Option confirmation receiver is no longer active".to_string())?;
    Ok(())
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
                seed_builtin_agents_db(&db_path)?;
                state.db_path = db_path.clone();
                state.log_path = log_path.clone();
                state.providers = load_providers_from_disk(&app_handle)?;
                state.system_config = load_system_config_from_disk(&app_handle)?;
                state.openrouter_catalog = load_openrouter_catalog_db(&db_path)?;
                if !state.openrouter_catalog.is_empty() {
                    let (providers, _, _) = match_providers_with_catalog(
                        &state.providers,
                        &state.openrouter_catalog,
                        false,
                    );
                    state.providers = providers;
                }
                state.agents = load_agents_db(&db_path)?;
                if mcp_servers_store_exists(&app_handle)? {
                    let stored_servers = load_mcp_servers_from_disk(&app_handle)?;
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
                cancel_unresolved_option_confirmations_db(&db_path)?;
                state.conversations = conversations;
                state.messages.clear();
                state.runs.clear();
                state.tool_calls.clear();
                state.task_lists_by_conversation_id.clear();
                state.subagent_runs_by_conversation_id.clear();
                state.document_activities_by_conversation_id.clear();
                state.trace_nodes_by_conversation_id.clear();
                state.usage_events_by_conversation_id.clear();
                let conversation_ids = state
                    .conversations
                    .iter()
                    .map(|conversation| conversation.id.clone())
                    .collect::<Vec<_>>();
                for conversation_id in conversation_ids {
                    let messages = load_messages_db(&db_path, &conversation_id)?;
                    let runs = load_runs_db(&db_path, &conversation_id)?;
                    let tool_calls = load_tool_calls_db(&db_path, &conversation_id)?;
                    let subagent_runs = load_subagent_runs_db(&db_path, &conversation_id)?;
                    let document_activities =
                        list_document_activities_db(&db_path, &conversation_id)?;
                    let option_confirmations =
                        list_option_confirmations_db(&db_path, &conversation_id)?;
                    let trace_nodes = list_trace_nodes_db(&db_path, &conversation_id)?;
                    let usage_events = load_usage_events_db(&db_path, &conversation_id)?;
                    let task_list = get_task_list_db(&db_path, &conversation_id)?;
                    state.messages.insert(conversation_id.clone(), messages);
                    state.tool_calls.insert(conversation_id.clone(), tool_calls);
                    state
                        .subagent_runs_by_conversation_id
                        .insert(conversation_id.clone(), subagent_runs);
                    state
                        .document_activities_by_conversation_id
                        .insert(conversation_id.clone(), document_activities);
                    state
                        .trace_nodes_by_conversation_id
                        .insert(conversation_id.clone(), trace_nodes);
                    state
                        .usage_events_by_conversation_id
                        .insert(conversation_id.clone(), usage_events);
                    state.option_confirmations_by_conversation_id.insert(
                        conversation_id.clone(),
                        option_confirmations
                            .into_iter()
                            .filter(|item| item.resolved_at.is_none())
                            .collect(),
                    );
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
                let qp = app
                    .get_webview_window("quick-panel")
                    .expect("quick-panel window missing");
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
            provider_match_model_configs,
            provider_list_configs,
            provider_validate_config,
            openrouter_catalog_refresh,
            provider_reset_model_openrouter_defaults,
            conversation_usage_summary,
            system_config_get,
            system_config_meta,
            system_config_save,
            ai_assist_generate,
            agent_list,
            agent_save,
            agent_delete,
            conversation_create,
            conversation_list,
            conversation_update,
            conversation_delete,
            conversation_rollback,
            conversation_branch,
            message_list,
            message_retry,
            conversation_runs,
            tool_call_list,
            subagent_run_list,
            option_confirmation_list,
            task_list_get,
            document_collection_list,
            document_collection_save,
            document_list,
            document_get,
            document_save,
            document_import,
            document_delete,
            document_activity_list,
            trace_node_list,
            trace_node_search,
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
            option_confirmation_respond,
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
