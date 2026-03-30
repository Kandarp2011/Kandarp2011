"""Conversation Memory - Per-agent conversation history tracking.

Stores message history for each agent to provide context window
management, conversation retrieval, and context string generation.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ConversationMemory:
    """Stores conversation history for one or more agents.

    Each agent maintains its own message list. Messages include
    role (user/assistant/system), content, and timestamp.

    This is used by agents to maintain context across multiple
    LLM calls within a single task, and to provide context strings
    for new prompts.

    Attributes:
        _history: Dict mapping agent name to list of message dicts.
        max_messages_per_agent: Maximum messages to keep per agent
                                 before older ones are dropped.
    """

    def __init__(self, max_messages_per_agent: int = 100):
        """Initialize ConversationMemory.

        Args:
            max_messages_per_agent: Rolling window size per agent.
                                    Oldest messages are dropped when exceeded.
        """
        self._history: Dict[str, List[dict]] = {}
        self.max_messages_per_agent = max_messages_per_agent

    def add_message(
        self,
        agent: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> None:
        """Add a message to an agent's conversation history.

        Args:
            agent: Agent identifier (e.g. 'backend_agent').
            role: Message role: 'user', 'assistant', or 'system'.
            content: Message content text.
            metadata: Optional extra metadata to attach.
        """
        if agent not in self._history:
            self._history[agent] = []

        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }
        self._history[agent].append(message)

        # Rolling window: drop oldest if over limit
        if len(self._history[agent]) > self.max_messages_per_agent:
            self._history[agent] = self._history[agent][-self.max_messages_per_agent:]

        logger.debug(f"ConversationMemory: [{agent}] +{role} ({len(content)} chars)")

    def get_history(self, agent: Optional[str] = None) -> List[dict]:
        """Retrieve message history for an agent, or all agents.

        Args:
            agent: Agent name to retrieve history for.
                   If None, returns all messages across all agents.

        Returns:
            List of message dicts with role, content, timestamp.
        """
        if agent is not None:
            return list(self._history.get(agent, []))

        # All agents combined, sorted by timestamp
        all_messages = []
        for msgs in self._history.values():
            all_messages.extend(msgs)
        all_messages.sort(key=lambda m: m.get("timestamp", ""))
        return all_messages

    def get_last_n(self, agent: str, n: int) -> List[dict]:
        """Return the last N messages for an agent.

        Args:
            agent: Agent name.
            n: Number of most recent messages to return.

        Returns:
            List of up to n most recent messages.
        """
        history = self._history.get(agent, [])
        return history[-n:] if len(history) >= n else list(history)

    def get_context_string(
        self,
        agent: str,
        last_n: int = 10,
        include_timestamps: bool = False,
    ) -> str:
        """Build a formatted context string from recent conversation history.

        Formats the last_n messages as a readable conversation transcript
        suitable for prepending to LLM prompts.

        Args:
            agent: Agent name to retrieve context for.
            last_n: Number of most recent messages to include.
            include_timestamps: Whether to include timestamps in output.

        Returns:
            Formatted conversation string.
        """
        messages = self.get_last_n(agent, last_n)

        if not messages:
            return ""

        lines = ["--- Conversation History ---"]
        for msg in messages:
            role = msg["role"].upper()
            content = msg["content"]
            if include_timestamps:
                ts = msg.get("timestamp", "")[:19]
                lines.append(f"[{ts}] {role}: {content}")
            else:
                lines.append(f"{role}: {content}")
        lines.append("--- End of History ---")

        return "\n".join(lines)

    def clear(self, agent: Optional[str] = None) -> None:
        """Clear conversation history for an agent or all agents.

        Args:
            agent: Agent name to clear. If None, clears all agents.
        """
        if agent is not None:
            if agent in self._history:
                self._history[agent] = []
                logger.debug(f"ConversationMemory: Cleared history for '{agent}'")
        else:
            self._history.clear()
            logger.debug("ConversationMemory: Cleared all history")

    def message_count(self, agent: Optional[str] = None) -> int:
        """Return the number of stored messages.

        Args:
            agent: Agent name to count, or None for total across all agents.

        Returns:
            Integer message count.
        """
        if agent is not None:
            return len(self._history.get(agent, []))
        return sum(len(msgs) for msgs in self._history.values())

    def get_agents(self) -> List[str]:
        """Return list of agent names that have conversation history.

        Returns:
            List of agent name strings.
        """
        return [agent for agent, msgs in self._history.items() if msgs]

    def get_role_messages(self, agent: str, role: str) -> List[dict]:
        """Return all messages with a specific role for an agent.

        Args:
            agent: Agent name.
            role: Message role to filter for ('user', 'assistant', 'system').

        Returns:
            List of matching message dicts.
        """
        return [
            m for m in self._history.get(agent, [])
            if m.get("role") == role
        ]

    def to_openai_format(
        self,
        agent: str,
        last_n: int = 20,
        system_prompt: Optional[str] = None,
    ) -> List[dict]:
        """Return messages in OpenAI chat completions format.

        Formats messages as [{'role': ..., 'content': ...}] dicts,
        suitable for direct use in OpenAI/OpenRouter API calls.

        Args:
            agent: Agent name.
            last_n: Number of recent messages to include.
            system_prompt: Optional system message to prepend.

        Returns:
            List of {'role': str, 'content': str} dicts.
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        for msg in self.get_last_n(agent, last_n):
            if msg["role"] in ("user", "assistant", "system"):
                messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })

        return messages

    def __repr__(self) -> str:
        total = self.message_count()
        agents = len(self._history)
        return f"ConversationMemory(agents={agents}, total_messages={total})"
