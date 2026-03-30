"""CEO Agent - Top-level orchestrator that analyzes project requirements.

The CEO agent is responsible for understanding the user's project description,
breaking it down into actionable tasks, assigning them to the right specialist
agents, and returning a structured execution plan.
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional

from rich.console import Console

console = Console()


@dataclass
class Task:
    """Represents a single task in the project plan."""

    id: str
    agent: str
    task: str
    description: str
    dependencies: List[str] = field(default_factory=list)
    priority: int = 5
    estimated_files: int = 2


@dataclass
class ProjectPlan:
    """Complete project plan produced by the CEO agent."""

    project_name: str
    project_description: str
    tech_stack: List[str]
    tasks: List[Task]
    estimated_total_files: int = 0

    def __post_init__(self):
        if self.estimated_total_files == 0:
            self.estimated_total_files = sum(t.estimated_files for t in self.tasks)


_CEO_SYSTEM_PROMPT = """You are the CEO of an elite AI software company. Your role is to analyze
software project requirements and decompose them into clearly defined tasks for your specialist agents.

Your specialist agents are:
- backend_agent   : FastAPI, SQLAlchemy, Pydantic, REST/GraphQL APIs, databases
- ui_agent        : React, TypeScript, Tailwind CSS, component libraries, pages
- devops_agent    : Docker, docker-compose, GitHub Actions CI/CD, Nginx, deployment
- qa_agent        : pytest, Jest, integration tests, e2e tests, test coverage
- docs_agent      : README.md, API documentation, architecture diagrams, CONTRIBUTING.md
- security_agent  : OWASP hardening, .env.example, auth middleware, secrets management

Guidelines for creating the plan:
1. Every real project needs backend_agent, docs_agent, devops_agent, and qa_agent at minimum.
2. If there is any frontend/UI requirement, include ui_agent.
3. security_agent should always run after backend_agent.
4. qa_agent depends on whichever agent produces code to test.
5. docs_agent should run last.
6. Keep tasks focused - one agent handles one logical concern per task.
7. Assign realistic priorities (1=highest, 10=lowest).
8. Estimate file counts honestly.
"""

_CEO_USER_PROMPT_TEMPLATE = """Analyze the following project description and create a comprehensive execution plan.

PROJECT DESCRIPTION:
{description}

Return ONLY a valid JSON object (no markdown, no explanation) with this exact structure:
{{
  "project_name": "short-kebab-case-name",
  "project_description": "one sentence summary",
  "tech_stack": ["Python", "FastAPI", "React", "..."],
  "tasks": [
    {{
      "id": "T001",
      "agent": "backend_agent",
      "task": "Create FastAPI application with user authentication",
      "description": "Build a complete FastAPI backend with JWT auth, user registration/login endpoints, SQLAlchemy models for User, and Pydantic schemas. Include password hashing with bcrypt.",
      "dependencies": [],
      "priority": 1,
      "estimated_files": 6
    }},
    {{
      "id": "T002",
      "agent": "ui_agent",
      "task": "Build React frontend with auth pages",
      "description": "Create a React + TypeScript application with Tailwind CSS. Implement Login, Register, and Dashboard pages. Use React Router for navigation and axios for API calls.",
      "dependencies": ["T001"],
      "priority": 2,
      "estimated_files": 8
    }},
    {{
      "id": "T003",
      "agent": "security_agent",
      "task": "Security hardening and environment configuration",
      "description": "Review authentication implementation for OWASP vulnerabilities. Create .env.example with all required environment variables. Add rate limiting and CORS configuration.",
      "dependencies": ["T001"],
      "priority": 3,
      "estimated_files": 3
    }},
    {{
      "id": "T004",
      "agent": "devops_agent",
      "task": "Containerize application and set up CI/CD",
      "description": "Create Dockerfile for backend and frontend, docker-compose.yml for local development, GitHub Actions workflow for testing and deployment.",
      "dependencies": ["T001", "T002"],
      "priority": 4,
      "estimated_files": 4
    }},
    {{
      "id": "T005",
      "agent": "qa_agent",
      "task": "Write comprehensive test suite",
      "description": "Create pytest tests for all API endpoints, authentication flows, and edge cases. Add Jest tests for React components. Include fixtures and mocks.",
      "dependencies": ["T001", "T002"],
      "priority": 5,
      "estimated_files": 5
    }},
    {{
      "id": "T006",
      "agent": "docs_agent",
      "task": "Write complete project documentation",
      "description": "Create README.md with setup instructions, API documentation with all endpoints, architecture diagram, and CONTRIBUTING.md.",
      "dependencies": ["T001", "T002", "T004", "T005"],
      "priority": 6,
      "estimated_files": 4
    }}
  ]
}}

Tailor the plan specifically to the described project. Be specific about what each agent should build.
"""


def _extract_json(text: str) -> str:
    """Extract JSON from text that may contain markdown code blocks or prose."""
    # Try direct parse first
    stripped = text.strip()
    if stripped.startswith("{"):
        return stripped

    # Look for ```json ... ``` or ``` ... ```
    patterns = [
        r"```json\s*([\s\S]+?)\s*```",
        r"```\s*([\s\S]+?)\s*```",
        r"(\{[\s\S]+\})",
    ]
    for pattern in patterns:
        match = re.search(pattern, stripped)
        if match:
            candidate = match.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                continue

    return stripped


class CEOAgent:
    """CEO Agent responsible for analyzing requirements and creating project plans.

    This is the top-level orchestrator that turns a natural language project
    description into a structured, dependency-resolved task plan.
    """

    def __init__(self, llm_router, config: dict):
        """Initialize the CEO agent.

        Args:
            llm_router: LLMRouter instance for calling LLMs.
            config: Application configuration dict.
        """
        self.llm_router = llm_router
        self.config = config

    async def analyze_request(self, description: str) -> dict:
        """Call the LLM to analyze the project description and return raw JSON dict.

        Args:
            description: User's project description string.

        Returns:
            Parsed dict with project plan data.

        Raises:
            ValueError: If LLM response cannot be parsed as valid JSON.
        """
        user_prompt = _CEO_USER_PROMPT_TEMPLATE.format(description=description)

        console.print("[dim]CEO: Calling LLM for project analysis...[/dim]")
        raw_response = await self.llm_router.generate(
            prompt=user_prompt,
            system_prompt=_CEO_SYSTEM_PROMPT,
            max_tokens=4096,
        )

        json_str = _extract_json(raw_response)
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"CEO: LLM returned unparseable JSON: {e}\nRaw response (first 500 chars): {raw_response[:500]}"
            )

        return data

    async def create_project_plan(self, description: str) -> ProjectPlan:
        """Analyze the description and return a fully structured ProjectPlan.

        Args:
            description: User's natural language project description.

        Returns:
            ProjectPlan dataclass with all tasks populated.
        """
        max_retries = self.config.get("max_retries", 3)

        for attempt in range(1, max_retries + 1):
            try:
                data = await self.analyze_request(description)
                tasks = [
                    Task(
                        id=t.get("id", f"T{i:03d}"),
                        agent=t.get("agent", "backend_agent"),
                        task=t.get("task", ""),
                        description=t.get("description", ""),
                        dependencies=t.get("dependencies", []),
                        priority=int(t.get("priority", 5)),
                        estimated_files=int(t.get("estimated_files", 2)),
                    )
                    for i, t in enumerate(data.get("tasks", []), start=1)
                ]

                if not tasks:
                    raise ValueError("CEO: No tasks found in plan.")

                return ProjectPlan(
                    project_name=data.get("project_name", "ai-project"),
                    project_description=data.get("project_description", description),
                    tech_stack=data.get("tech_stack", []),
                    tasks=tasks,
                )
            except Exception as e:
                console.print(f"[yellow]CEO attempt {attempt}/{max_retries} failed:[/yellow] {e}")
                if attempt == max_retries:
                    console.print("[red]CEO: All retries exhausted. Using fallback plan.[/red]")
                    return self._fallback_plan(description)

        return self._fallback_plan(description)

    def _fallback_plan(self, description: str) -> ProjectPlan:
        """Return a minimal fallback plan when LLM fails.

        Args:
            description: Original project description.

        Returns:
            A basic ProjectPlan with default tasks.
        """
        return ProjectPlan(
            project_name="ai-project",
            project_description=description,
            tech_stack=["Python", "FastAPI"],
            tasks=[
                Task(
                    id="T001",
                    agent="backend_agent",
                    task="Create core application",
                    description=f"Build the core application based on: {description}",
                    dependencies=[],
                    priority=1,
                    estimated_files=5,
                ),
                Task(
                    id="T002",
                    agent="devops_agent",
                    task="Set up deployment configuration",
                    description="Create Dockerfile and docker-compose.yml",
                    dependencies=["T001"],
                    priority=2,
                    estimated_files=3,
                ),
                Task(
                    id="T003",
                    agent="docs_agent",
                    task="Write project documentation",
                    description="Create README.md and basic documentation",
                    dependencies=["T001"],
                    priority=3,
                    estimated_files=2,
                ),
            ],
        )
