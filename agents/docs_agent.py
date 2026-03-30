"""Docs Agent - Specializes in technical documentation generation.

Creates README files, API documentation, architecture diagrams (ASCII),
CONTRIBUTING guides, and developer onboarding materials.
"""

import logging

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_DOCS_SYSTEM_PROMPT = """You are a senior technical writer and documentation engineer.

Your expertise:
- Clear, concise technical writing for developer audiences
- README.md files that actually help developers get started quickly
- OpenAPI/Swagger documentation descriptions
- Architecture decision records (ADRs)
- API reference documentation with request/response examples
- ASCII art diagrams for architecture and data flow
- Contributing guidelines and code of conduct
- Changelog maintenance (CHANGELOG.md using Keep a Changelog format)
- Developer onboarding documentation
- Deployment runbooks

Documentation standards:
- Start with a brief, punchy project description
- Always include: Prerequisites, Installation, Quick Start, Configuration
- Code blocks with syntax highlighting for all commands and code examples
- Table of Contents for documents longer than 3 sections
- Badge lines (build status, coverage, version)
- Actual working commands - not "run the appropriate command"
- API examples using curl and Python requests
- Architecture diagrams using ASCII art (boxes and arrows)
- Environment variables documented with type, required/optional, default, description

You produce documentation that developers actually want to read and that gets them productive immediately.
"""


class DocsAgent(BaseAgent):
    """Specialist agent for technical documentation.

    Generates README, API docs, architecture diagrams, CONTRIBUTING guide,
    and other developer-facing documentation.
    """

    def _build_system_prompt(self) -> str:
        """Return the docs-specialized system prompt."""
        return _DOCS_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a documentation task.

        Scans the workspace for existing files to understand the project
        structure, then generates appropriate documentation.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"DocsAgent executing task {task.id}: {task.task}")

        # Gather context from workspace
        project_context = self._gather_project_context()

        prompt = self._build_task_prompt(task, project_context)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"DocsAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("DocsAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "README.md", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import re
        summary = f"Docs task '{task.task}' completed. {len(created)} documentation files created."
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)

        return AgentResult(
            success=True,
            files_created=created,
            output=summary,
            raw_response=raw_response,
        )

    def _gather_project_context(self) -> str:
        """Scan workspace to understand the project structure.

        Returns:
            String summary of the project for documentation context.
        """
        files_by_type: dict = {
            "python": [],
            "typescript": [],
            "docker": [],
            "config": [],
            "other": [],
        }

        for p in self.workspace_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = str(p.relative_to(self.workspace_dir))
            if any(skip in rel for skip in ["__pycache__", ".git", "node_modules", ".logs"]):
                continue

            if p.suffix == ".py":
                files_by_type["python"].append(rel)
            elif p.suffix in [".ts", ".tsx", ".js", ".jsx"]:
                files_by_type["typescript"].append(rel)
            elif p.name in ["Dockerfile", "docker-compose.yml", "docker-compose.yaml"]:
                files_by_type["docker"].append(rel)
            elif p.suffix in [".yaml", ".yml", ".toml", ".ini", ".json"]:
                files_by_type["config"].append(rel)
            else:
                files_by_type["other"].append(rel)

        lines = []
        for category, file_list in files_by_type.items():
            if file_list:
                lines.append(f"\n{category.upper()} FILES:")
                for f in file_list[:20]:
                    lines.append(f"  {f}")

        return "\n".join(lines) if lines else "Empty workspace - generating documentation for a new project."

    def _build_task_prompt(self, task, project_context: str) -> str:
        """Construct a detailed LLM prompt for a documentation task.

        Args:
            task: Task object with description.
            project_context: String listing discovered workspace files.

        Returns:
            Formatted prompt string.
        """
        return f"""You are writing comprehensive documentation for a software project.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

PROJECT FILES DISCOVERED:
{project_context}

DOCUMENTATION REQUIREMENTS:
- Create a complete README.md with badges, description, features list, installation, usage, API examples
- Include an architecture section with ASCII art diagram showing components and their connections
- Document all environment variables in a table (Variable | Type | Required | Default | Description)
- Include a Quick Start section that gets someone running in under 5 minutes
- CONTRIBUTING.md with development setup, branch naming, commit message format, PR process
- API.md with all endpoints documented (method, path, request body, response, curl example)
- CHANGELOG.md with Keep a Changelog format (initial entry for v0.1.0)

README.md STRUCTURE:
```
# Project Name

> One-line description

[Badges: build, coverage, license, version]

## Features
## Prerequisites
## Installation
## Quick Start
## Configuration (env vars table)
## API Reference (or link to API.md)
## Architecture (ASCII diagram)
## Development
## Testing
## Deployment
## Contributing
## License
```

The ASCII architecture diagram should show:
- Client -> Load Balancer/Nginx -> Backend API -> Database
- Include any caching layer (Redis), worker queues, etc.
- Use box characters: ┌─┐ │ └─┘ and arrows: -> <- <->

{self._build_file_response_format()}"""
