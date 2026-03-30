"""Backend Agent - Specializes in FastAPI/Django/Node.js backend development.

Generates complete, production-ready backend code including API routes,
database models, authentication, middleware, and configuration files.
"""

import logging
from typing import List

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_BACKEND_SYSTEM_PROMPT = """You are an elite backend engineer specializing in Python web APIs.

Your expertise:
- FastAPI with async/await, dependency injection, and middleware
- SQLAlchemy 2.0 async ORM with Alembic migrations
- Pydantic v2 models for request/response validation
- JWT authentication with python-jose and passlib[bcrypt]
- RESTful API design following OpenAPI 3.0 standards
- PostgreSQL / SQLite with proper connection pooling
- Redis for caching and rate limiting
- Proper error handling with custom exception classes
- Environment-based configuration using pydantic-settings
- CORS, request ID middleware, structured logging

Code standards:
- Always use type hints everywhere
- Every function has a docstring
- Use async def for all route handlers
- Models in models.py, routes in routers/, schemas in schemas.py
- Separate database.py for engine/session setup
- main.py as the FastAPI app entry point
- requirements.txt with pinned versions
- .env.example with all required variables

You produce complete, runnable code - never use placeholder comments or TODO markers.
"""


class BackendAgent(BaseAgent):
    """Specialist agent for backend API development.

    Generates FastAPI applications with full auth, models, routes,
    middleware, and configuration based on task descriptions.
    """

    def _build_system_prompt(self) -> str:
        """Return the backend-specialized system prompt."""
        return _BACKEND_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a backend development task.

        Calls the LLM with a detailed backend-focused prompt and writes
        all generated files to the workspace.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"BackendAgent executing task {task.id}: {task.task}")

        prompt = self._build_task_prompt(task)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"BackendAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            # Try to salvage by wrapping the response as a single Python file
            logger.warning("BackendAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "backend/main.py", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import json as _json
        summary_data = {}
        try:
            import re
            m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
            if m:
                summary_data["summary"] = m.group(1)
        except Exception:
            pass

        return AgentResult(
            success=True,
            files_created=created,
            output=summary_data.get("summary", f"Backend task '{task.task}' completed. {len(created)} files created."),
            raw_response=raw_response,
        )

    def _build_task_prompt(self, task) -> str:
        """Construct a detailed LLM prompt for a backend task.

        Args:
            task: Task object with description.

        Returns:
            Formatted prompt string.
        """
        return f"""You are building a production-ready Python backend.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

TECHNOLOGY REQUIREMENTS:
- FastAPI as the web framework
- Pydantic v2 for all data models and validation
- SQLAlchemy 2.0 with async sessions (use asyncpg or aiosqlite)
- JWT authentication (python-jose, passlib[bcrypt]) if auth is mentioned
- Proper project structure with separation of concerns
- Include a requirements.txt with all dependencies
- Include a .env.example file
- Include an alembic.ini and a migration stub if database models are created
- All routes must have proper HTTP status codes, error handling, and docstrings
- Use APIRouter for route grouping
- Add CORS middleware in main.py

EXPECTED FILE STRUCTURE (adapt as needed):
- backend/main.py          (FastAPI app, middleware, router registration)
- backend/config.py        (pydantic-settings Settings class)
- backend/database.py      (SQLAlchemy async engine and session)
- backend/models.py        (SQLAlchemy ORM models)
- backend/schemas.py       (Pydantic request/response schemas)
- backend/routers/auth.py  (auth endpoints if needed)
- backend/routers/api.py   (main resource endpoints)
- backend/dependencies.py  (FastAPI dependency functions)
- backend/requirements.txt (all Python dependencies)
- backend/.env.example     (environment variable template)

{self._build_file_response_format()}"""
