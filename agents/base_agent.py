"""Base Agent - Abstract base class for all AI company specialist agents.

Every agent inherits from BaseAgent which provides LLM access, workspace
file management, memory, and a consistent interface for the executor.
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console

console = Console()
logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    """Result of an agent task execution.

    Attributes:
        success: Whether the task completed successfully.
        files_created: List of relative file paths created in the workspace.
        output: Human-readable summary of what was done.
        errors: List of error messages encountered.
        raw_response: Raw LLM response for debugging.
    """

    success: bool
    files_created: List[str] = field(default_factory=list)
    output: str = ""
    errors: List[str] = field(default_factory=list)
    raw_response: str = ""

    def __repr__(self) -> str:
        return (
            f"AgentResult(success={self.success}, "
            f"files={len(self.files_created)}, "
            f"errors={len(self.errors)})"
        )


def _extract_json_from_response(text: str) -> Optional[dict]:
    """Parse JSON from an LLM response that may include markdown or prose.

    Tries multiple extraction strategies in order of specificity.

    Args:
        text: Raw LLM response text.

    Returns:
        Parsed dict, or None if all strategies fail.
    """
    # Strategy 1: direct parse
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract from ```json ... ``` blocks
    json_block = re.search(r"```json\s*([\s\S]+?)\s*```", stripped)
    if json_block:
        try:
            return json.loads(json_block.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: extract from ``` ... ``` blocks
    code_block = re.search(r"```\s*([\s\S]+?)\s*```", stripped)
    if code_block:
        try:
            return json.loads(code_block.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 4: find the outermost { ... } in the text
    brace_match = re.search(r"(\{[\s\S]*\})", stripped)
    if brace_match:
        try:
            return json.loads(brace_match.group(1))
        except json.JSONDecodeError:
            pass

    return None


class BaseAgent(ABC):
    """Abstract base class for all specialist AI agents.

    Subclasses must implement:
        - execute(task) -> AgentResult
        - _build_system_prompt() -> str

    Attributes:
        name: Agent identifier string.
        role: Short description of this agent's role.
        llm_router: LLMRouter for calling the LLM.
        tools: Dict of available tool instances.
        memory: ConversationMemory for this agent's history.
        config: Application configuration dict.
    """

    def __init__(
        self,
        name: str,
        role: str,
        llm_router,
        tools: Dict[str, Any],
        memory,
        config: dict,
    ):
        """Initialize the base agent.

        Args:
            name: Agent name (e.g. 'backend_agent').
            role: Short role description.
            llm_router: LLMRouter instance for LLM access.
            tools: Dict mapping tool name to tool instance.
            memory: ConversationMemory instance.
            config: Application configuration dict.
        """
        self.name = name
        self.role = role
        self.llm_router = llm_router
        self.tools = tools
        self.memory = memory
        self.config = config

        workspace_root = config.get("workspace_dir", "workspace")
        self.workspace_dir = Path(workspace_root)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    async def execute(self, task) -> AgentResult:
        """Execute the given task and return a structured result.

        Args:
            task: Task dataclass from the CEO plan (has .id, .task, .description).

        Returns:
            AgentResult with success status, created files, and output.
        """
        ...

    @abstractmethod
    def _build_system_prompt(self) -> str:
        """Build the system prompt specific to this agent's role.

        Returns:
            System prompt string for this agent.
        """
        ...

    async def _call_llm(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 4096,
    ) -> str:
        """Call the LLM router and return the text response.

        Adds the exchange to conversation memory automatically.

        Args:
            prompt: The user/task prompt.
            system_prompt: Optional system prompt override.
            max_tokens: Maximum tokens to generate.

        Returns:
            Raw LLM response string.
        """
        sys_prompt = system_prompt or self._build_system_prompt()

        # Add to conversation memory
        if self.memory:
            self.memory.add_message(self.name, "user", prompt[:200] + "...")

        response = await self.llm_router.generate(
            prompt=prompt,
            system_prompt=sys_prompt,
            max_tokens=max_tokens,
        )

        if self.memory:
            self.memory.add_message(self.name, "assistant", response[:200] + "...")

        return response

    def _save_to_workspace(self, filename: str, content: str) -> str:
        """Write a file to the workspace directory.

        Creates any necessary parent directories. Returns the full path.

        Args:
            filename: Relative path within workspace (e.g. 'src/api/routes.py').
            content: File content to write.

        Returns:
            Absolute path string of the written file.
        """
        target = self.workspace_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        logger.debug(f"{self.name}: wrote {target}")
        return str(target)

    def _parse_files_response(self, raw_response: str) -> List[Dict[str, str]]:
        """Parse the standard {'files': [...]} JSON response from the LLM.

        Args:
            raw_response: Raw LLM response text.

        Returns:
            List of {'filename': ..., 'content': ...} dicts.
            Empty list if parsing fails.
        """
        data = _extract_json_from_response(raw_response)
        if not data:
            logger.warning(f"{self.name}: Could not parse JSON from LLM response.")
            return []

        files = data.get("files", [])
        if not isinstance(files, list):
            return []

        valid_files = []
        for f in files:
            if isinstance(f, dict) and "filename" in f and "content" in f:
                valid_files.append(f)
            else:
                logger.warning(f"{self.name}: Skipping malformed file entry: {f}")

        return valid_files

    def _write_files_from_response(
        self, files: List[Dict[str, str]], task
    ) -> List[str]:
        """Write all files from parsed LLM response to workspace.

        Args:
            files: List of {'filename': ..., 'content': ...} dicts.
            task: Task object for logging.

        Returns:
            List of relative file paths that were written.
        """
        created = []
        for f in files:
            filename = f["filename"]
            content = f["content"]
            try:
                self._save_to_workspace(filename, content)
                created.append(filename)
                console.print(f"  [dim green]+ {filename}[/dim green]")
            except Exception as e:
                logger.error(f"{self.name}: Failed to write {filename}: {e}")
        return created

    def _build_file_response_format(self) -> str:
        """Return the standard JSON response format instruction for prompts.

        Returns:
            Instruction string to append to agent prompts.
        """
        return """
Return ONLY a valid JSON object (no markdown wrapper, no explanation outside the JSON) with this exact structure:
{
  "files": [
    {
      "filename": "relative/path/to/file.ext",
      "content": "complete file content here"
    }
  ],
  "summary": "Brief description of what was created"
}

CRITICAL RULES:
- Every file must be complete and production-ready - no placeholders, no TODOs
- Use proper indentation (4 spaces for Python, 2 spaces for JS/TS/JSON/YAML)
- Include all necessary imports
- The JSON must be valid - escape special characters in content strings properly
- Do not truncate any file content
"""
