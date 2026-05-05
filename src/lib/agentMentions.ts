import type { AgentDefinition } from "./types";

const MENTION_QUERY_RE = /(^|\s)@([^\s@]*)$/u;
const MENTION_RE = /(^|\s)@([^\s@]+)/u;

function escapeRegExp(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function getAgentMentionQuery(value: string) {
  const match = value.match(MENTION_QUERY_RE);
  return match ? match[2].toLowerCase() : undefined;
}

export function resolveMentionedAgent(value: string, agents: AgentDefinition[]) {
  const match = value.match(MENTION_RE);
  if (!match) return undefined;
  const name = match[2].toLowerCase();
  return agents.find((agent) => agent.enabled && agent.name.toLowerCase() === name);
}

export function stripFirstAgentMention(value: string, agents: AgentDefinition[]) {
  const agent = resolveMentionedAgent(value, agents);
  if (!agent) return value;
  return value.replace(new RegExp(`(^|\\s)@${escapeRegExp(agent.name)}(?=\\s|$)`, "iu"), " ").replace(/\s+/g, " ").trim();
}

export function filterAgentMentionOptions(value: string, agents: AgentDefinition[]) {
  const query = getAgentMentionQuery(value);
  if (query === undefined) return [];
  return agents
    .filter((agent) => agent.enabled)
    .filter((agent) => {
      const haystack = `${agent.name} ${agent.description ?? ""}`.toLowerCase();
      return haystack.includes(query);
    })
    .slice(0, 6);
}

export function applyAgentMention(value: string, agent: AgentDefinition) {
  if (getAgentMentionQuery(value) === undefined) return `${value.trimEnd()} @${agent.name} `;
  return value.replace(MENTION_QUERY_RE, `$1@${agent.name} `);
}

export function removeActiveAgentMention(value: string, agent: AgentDefinition) {
  return value.replace(new RegExp(`(^|\\s)@${escapeRegExp(agent.name)}(?=\\s|$)\\s*`, "iu"), "$1").replace(/\s+/g, " ").trimStart();
}
