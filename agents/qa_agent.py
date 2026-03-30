"""QA Agent - Specializes in testing: unit, integration, and end-to-end.

Generates comprehensive test suites using pytest, Jest, Playwright,
and can optionally run existing tests via the shell tool.
"""

import logging
from pathlib import Path

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_QA_SYSTEM_PROMPT = """You are an elite QA engineer and test automation specialist.

Your expertise:
- pytest with fixtures, parametrize, markers, and conftest.py
- pytest-asyncio for testing async FastAPI endpoints
- httpx.AsyncClient for FastAPI integration tests
- Factory-boy or custom fixtures for test data generation
- Mocking with unittest.mock and pytest-mock
- Coverage measurement with pytest-cov
- Jest and React Testing Library for frontend unit/integration tests
- Playwright or Cypress for end-to-end browser tests
- Test data builders and object mothers pattern
- Property-based testing with Hypothesis

Test standards:
- AAA pattern: Arrange, Act, Assert
- Descriptive test names: test_<what>_<when>_<expected>
- Tests are independent - no shared mutable state between tests
- Database tests use transactions that are rolled back after each test
- Fixtures in conftest.py
- Every API endpoint has at least: happy path, auth error, validation error, not-found
- Frontend components test: renders correctly, user interactions, error states
- Minimum 80% code coverage target

You produce complete test files that actually test real functionality - no trivial/placeholder tests.
"""


class QAAgent(BaseAgent):
    """Specialist agent for test suite creation and execution.

    Generates comprehensive pytest and Jest test files, and can
    optionally execute tests using the shell tool.
    """

    def _build_system_prompt(self) -> str:
        """Return the QA-specialized system prompt."""
        return _QA_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a QA testing task.

        Generates test files via LLM and optionally runs them.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"QAAgent executing task {task.id}: {task.task}")

        # Check for existing backend files to test
        existing_files = self._scan_workspace_for_code()

        prompt = self._build_task_prompt(task, existing_files)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"QAAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("QAAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "tests/test_main.py", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        # Optionally run the tests if shell_tool is available
        test_output = ""
        test_run_success = True
        shell_tool = self.tools.get("shell_tool")
        if shell_tool and created:
            test_dir = str(self.workspace_dir / "tests")
            run_result = shell_tool.run_command(
                f"python -m pytest {test_dir} -v --tb=short --no-header -q 2>&1 || true",
                cwd=str(self.workspace_dir),
                timeout=60,
            )
            test_output = run_result.stdout[:2000] if run_result.stdout else ""
            if test_output:
                logger.info(f"QAAgent test run output: {test_output[:500]}")

        import re
        summary = f"QA task '{task.task}' completed. {len(created)} test files created."
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)
        if test_output:
            summary += f"\n\nTest run output:\n{test_output}"

        return AgentResult(
            success=True,
            files_created=created,
            output=summary,
            raw_response=raw_response,
        )

    def _scan_workspace_for_code(self) -> str:
        """Scan workspace for existing Python/TypeScript files to inform test generation.

        Returns:
            String listing found source files.
        """
        found = []
        for ext in ["**/*.py", "**/*.ts", "**/*.tsx"]:
            for p in self.workspace_dir.glob(ext):
                rel = p.relative_to(self.workspace_dir)
                # Skip test files and __pycache__
                if "test" not in str(rel) and "__pycache__" not in str(rel) and "node_modules" not in str(rel):
                    found.append(str(rel))

        return "\n".join(found[:30]) if found else "No existing source files found."

    def _build_task_prompt(self, task, existing_files: str) -> str:
        """Construct a detailed LLM prompt for a QA task.

        Args:
            task: Task object with description.
            existing_files: String listing existing source files.

        Returns:
            Formatted prompt string.
        """
        return f"""You are writing a comprehensive test suite for a software project.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

EXISTING SOURCE FILES IN WORKSPACE:
{existing_files}

TESTING REQUIREMENTS:
- Write pytest tests for all Python/FastAPI backend code
- Write Jest + React Testing Library tests for React frontend components
- Include conftest.py with fixtures for database setup and auth tokens
- Test all happy paths AND error cases
- Use parametrize for testing multiple input variations
- Mock external dependencies (email services, payment APIs, etc.)
- Include integration tests that test the full request/response cycle
- Add a pytest.ini or setup.cfg with pytest configuration
- Tests must be self-contained (no external services required to run)

REQUIRED TEST FILES:
- tests/__init__.py
- tests/conftest.py          (pytest fixtures: db session, test client, auth headers)
- tests/test_auth.py         (authentication endpoint tests if applicable)
- tests/test_api.py          (main API endpoint tests)
- tests/test_models.py       (model/schema validation tests)
- tests/test_integration.py  (end-to-end flow tests)
- frontend/src/__tests__/    (Jest component tests if frontend exists)
- pytest.ini                 (pytest configuration with asyncio mode)

IMPORTANT: Write tests that actually test real logic - not trivial "it renders" tests.
Each test should have a clear assertion about expected behavior.

{self._build_file_response_format()}"""
