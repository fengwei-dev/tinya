import type { AgentDefinition } from "./types";

export function getAgentMentionQuery(value: string) {
  const match = value.match(/(^|\s)@([a-zA-Z0-9_-]*)$/);
  return match ? match[2].toLowerCase() : undefined;
}

export function resolveMentionedAgent(value: string, agents: AgentDefinition[]) {
  const match = value.match(/(^|\s)@([a-zA-Z0-9_-]+)/);
  if (!match) return undefined;
  const slug = match[2].toLowerCase();
  return agents.find((agent) => agent.enabled && agent.slug.toLowerCase() === slug);
}

export function stripFirstAgentMention(value: string, agents: AgentDefinition[]) {
  const agent = resolveMentionedAgent(value, agents);
  if (!agent) return value;
  return value.replace(new RegExp(`(^|\\s)@${agent.slug}\\b`, "i"), " ").replace(/\s+/g, " ").trim();
}

export function filterAgentMentionOptions(value: string, agents: AgentDefinition[]) {
  const query = getAgentMentionQuery(value);
  if (query === undefined) return [];
  return agents
    .filter((agent) => agent.enabled)
    .filter((agent) => {
      const haystack = `${agent.slug} ${agent.name} ${agent.description ?? ""}`.toLowerCase();
      return haystack.includes(query);
    })
    .slice(0, 6);
}

export function applyAgentMention(value: string, agent: AgentDefinition) {
  if (getAgentMentionQuery(value) === undefined) return `${value.trimEnd()} @${agent.slug} `;
  return value.replace(/(^|\s)@[a-zA-Z0-9_-]*$/, `$1@${agent.slug} `);
}

export function removeActiveAgentMention(value: string, agent: AgentDefinition) {
  return value.replace(new RegExp(`(^|\\s)@${agent.slug}\\b\\s*`, "i"), "$1").replace(/\s+/g, " ").trimStart();
}
