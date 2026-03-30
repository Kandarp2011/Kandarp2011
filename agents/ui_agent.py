"""UI Agent - Specializes in React/Vue/Angular frontend development.

Generates complete, modern frontend code with TypeScript, Tailwind CSS,
component libraries, state management, and routing.
"""

import logging

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_UI_SYSTEM_PROMPT = """You are an elite frontend engineer specializing in modern React applications.

Your expertise:
- React 18 with functional components and hooks (useState, useEffect, useContext, useReducer, useMemo, useCallback)
- TypeScript with strict mode - every component and function is fully typed
- Tailwind CSS for styling - use utility classes, avoid inline styles
- React Router v6 for client-side routing
- Axios or React Query (TanStack Query) for data fetching
- React Hook Form + Zod for form validation
- Lucide React or Heroicons for icons
- Context API or Zustand for state management
- Vite as the build tool

Code standards:
- Every component in its own file
- Props interfaces defined with TypeScript
- Custom hooks extracted to hooks/ directory
- API calls centralized in services/ directory
- Reusable UI primitives in components/ui/
- Pages in pages/ directory
- Responsive design (mobile-first) using Tailwind breakpoints
- Accessible HTML (proper ARIA labels, semantic HTML5)
- Error boundaries and loading states for all async operations
- Proper .env setup with VITE_ prefix for environment variables

File structure:
- src/
  - components/    (reusable components)
  - pages/         (route-level page components)
  - hooks/         (custom hooks)
  - services/      (API service modules)
  - types/         (TypeScript type definitions)
  - utils/         (utility functions)
  - App.tsx
  - main.tsx
- public/
- package.json
- tsconfig.json
- vite.config.ts
- tailwind.config.js

You produce complete, beautiful, production-ready React code - never use placeholder comments.
"""


class UIAgent(BaseAgent):
    """Specialist agent for React/TypeScript frontend development.

    Generates complete React applications with modern tooling,
    TypeScript types, Tailwind styling, and proper architecture.
    """

    def _build_system_prompt(self) -> str:
        """Return the UI-specialized system prompt."""
        return _UI_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a frontend development task.

        Calls the LLM with a detailed React-focused prompt and writes
        all generated files to the workspace.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"UIAgent executing task {task.id}: {task.task}")

        prompt = self._build_task_prompt(task)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"UIAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("UIAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "frontend/src/App.tsx", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import re
        summary = f"Frontend task '{task.task}' completed. {len(created)} files created."
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)

        return AgentResult(
            success=True,
            files_created=created,
            output=summary,
            raw_response=raw_response,
        )

    def _build_task_prompt(self, task) -> str:
        """Construct a detailed LLM prompt for a frontend task.

        Args:
            task: Task object with description.

        Returns:
            Formatted prompt string.
        """
        return f"""You are building a production-ready React + TypeScript frontend application.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

TECHNOLOGY REQUIREMENTS:
- React 18 with functional components only (no class components)
- TypeScript (strict mode) with proper interfaces and types
- Tailwind CSS for all styling (no CSS modules, no styled-components)
- React Router v6 with proper route definitions in App.tsx
- Axios for API calls, with a centralized api service
- React Hook Form for any forms
- Lucide React for icons
- Proper loading states (spinner/skeleton) for async operations
- Error handling with user-friendly error messages
- Responsive design working on mobile, tablet, and desktop

REQUIRED FILES TO GENERATE:
- frontend/package.json        (with all dependencies and scripts)
- frontend/tsconfig.json       (TypeScript configuration)
- frontend/vite.config.ts      (Vite configuration)
- frontend/tailwind.config.js  (Tailwind configuration with content paths)
- frontend/postcss.config.js   (PostCSS for Tailwind)
- frontend/index.html          (HTML entry point)
- frontend/src/main.tsx        (React app entry point)
- frontend/src/App.tsx         (Router setup with all routes)
- frontend/src/types/index.ts  (TypeScript type definitions)
- frontend/src/services/api.ts (Axios instance and API functions)
- frontend/src/pages/*.tsx     (All page components)
- frontend/src/components/*.tsx (Reusable components)
- frontend/.env.example        (environment variable template)

DESIGN GUIDELINES:
- Use a clean, modern UI with a professional color scheme
- Use Tailwind's gray-900 or slate-900 for dark backgrounds where appropriate
- Cards with rounded-lg shadow-sm
- Buttons with proper hover/focus states
- Form inputs with consistent styling

{self._build_file_response_format()}"""
