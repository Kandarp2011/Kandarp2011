"""Code Runner - Execute Python code and test suites safely.

Provides utilities for running Python code strings, files, and
pytest test suites with result capture and parsing.
"""

import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Result of executing a Python code snippet or file.

    Attributes:
        output: Standard output from the execution.
        errors: Standard error / exception messages.
        success: True if exit code was 0.
        return_code: Process exit code.
    """

    output: str
    errors: str
    success: bool
    return_code: int

    def __repr__(self) -> str:
        return f"RunResult(success={self.success}, rc={self.return_code}, output_len={len(self.output)})"


@dataclass
class TestResult:
    """Result of running a pytest test suite.

    Attributes:
        output: Full pytest output.
        errors: Error messages from pytest.
        success: True if all tests passed.
        return_code: pytest exit code.
        passed: Number of tests that passed.
        failed: Number of tests that failed.
        errors_count: Number of errors (not failures).
        skipped: Number of skipped tests.
        test_files: List of test files that were run.
    """

    output: str
    errors: str
    success: bool
    return_code: int
    passed: int = 0
    failed: int = 0
    errors_count: int = 0
    skipped: int = 0
    test_files: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return a human-readable test summary string."""
        return (
            f"Tests: {self.passed} passed, {self.failed} failed, "
            f"{self.errors_count} errors, {self.skipped} skipped"
        )

    def __repr__(self) -> str:
        return f"TestResult(success={self.success}, {self.summary()})"


class CodeRunner:
    """Executes Python code and test suites in a controlled environment.

    Uses subprocess to isolate execution from the main process.
    Captures stdout and stderr, parses pytest output for statistics.

    Attributes:
        workspace_dir: Default working directory for code execution.
        timeout: Default execution timeout in seconds.
    """

    def __init__(self, config: dict, timeout: int = 60):
        """Initialize the CodeRunner.

        Args:
            config: Application config dict. Uses 'workspace_dir'.
            timeout: Default execution timeout in seconds.
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()
        self.timeout = timeout
        self.python_executable = sys.executable

    def run_python(
        self,
        code_str: Optional[str] = None,
        file_path: Optional[str] = None,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> RunResult:
        """Execute Python code from a string or file.

        Exactly one of code_str or file_path must be provided.

        Args:
            code_str: Python source code to execute as a string.
            file_path: Path to a Python file to execute (relative to workspace).
            cwd: Working directory for execution. Defaults to workspace_dir.
            timeout: Execution timeout in seconds.

        Returns:
            RunResult with output, errors, success status.

        Raises:
            ValueError: If neither or both of code_str/file_path are provided.
        """
        if code_str is None and file_path is None:
            raise ValueError("CodeRunner: Provide either code_str or file_path.")
        if code_str is not None and file_path is not None:
            raise ValueError("CodeRunner: Provide only one of code_str or file_path.")

        effective_cwd = cwd or str(self.workspace_dir)
        effective_timeout = timeout or self.timeout

        if code_str is not None:
            return self._run_code_string(code_str, effective_cwd, effective_timeout)
        else:
            return self._run_file(file_path, effective_cwd, effective_timeout)

    def _run_code_string(self, code: str, cwd: str, timeout: int) -> RunResult:
        """Execute a Python code string via a temp file.

        Args:
            code: Python source code.
            cwd: Working directory.
            timeout: Timeout in seconds.

        Returns:
            RunResult.
        """
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        try:
            result = subprocess.run(
                [self.python_executable, tmp_path],
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=timeout,
            )
            return RunResult(
                output=result.stdout,
                errors=result.stderr,
                success=result.returncode == 0,
                return_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            return RunResult(
                output="",
                errors=f"Execution timed out after {timeout}s",
                success=False,
                return_code=-1,
            )
        except Exception as e:
            return RunResult(output="", errors=str(e), success=False, return_code=-1)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def _run_file(self, file_path: str, cwd: str, timeout: int) -> RunResult:
        """Execute a Python file.

        Args:
            file_path: Relative path within workspace.
            cwd: Working directory.
            timeout: Timeout in seconds.

        Returns:
            RunResult.
        """
        full_path = self.workspace_dir / file_path
        if not full_path.exists():
            return RunResult(
                output="",
                errors=f"File not found: {file_path}",
                success=False,
                return_code=1,
            )

        try:
            result = subprocess.run(
                [self.python_executable, str(full_path)],
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=timeout,
            )
            return RunResult(
                output=result.stdout,
                errors=result.stderr,
                success=result.returncode == 0,
                return_code=result.returncode,
            )
        except subprocess.TimeoutExpired:
            return RunResult(
                output="",
                errors=f"Execution timed out after {timeout}s",
                success=False,
                return_code=-1,
            )
        except Exception as e:
            return RunResult(output="", errors=str(e), success=False, return_code=-1)

    def run_tests(
        self,
        test_path: str = "tests",
        extra_args: Optional[List[str]] = None,
        timeout: Optional[int] = None,
    ) -> TestResult:
        """Run pytest on the specified test path.

        Args:
            test_path: Relative path to test directory or file within workspace.
            extra_args: Additional pytest arguments (e.g. ['-v', '-k', 'test_auth']).
            timeout: Execution timeout in seconds (default: 120).

        Returns:
            TestResult with pass/fail counts and output.
        """
        full_test_path = self.workspace_dir / test_path
        effective_timeout = timeout or 120

        if not full_test_path.exists():
            return TestResult(
                output="",
                errors=f"Test path not found: {test_path}",
                success=False,
                return_code=1,
            )

        cmd = [
            self.python_executable,
            "-m",
            "pytest",
            str(full_test_path),
            "--tb=short",
            "--no-header",
            "-q",
        ]

        if extra_args:
            cmd.extend(extra_args)

        logger.info(f"CodeRunner: Running pytest on {test_path}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                cwd=str(self.workspace_dir),
                timeout=effective_timeout,
            )

            output = result.stdout + result.stderr
            parsed = self._parse_pytest_output(output)

            return TestResult(
                output=output,
                errors=result.stderr,
                success=result.returncode == 0,
                return_code=result.returncode,
                passed=parsed["passed"],
                failed=parsed["failed"],
                errors_count=parsed["errors"],
                skipped=parsed["skipped"],
                test_files=self._find_test_files(test_path),
            )

        except subprocess.TimeoutExpired:
            return TestResult(
                output="",
                errors=f"Test run timed out after {effective_timeout}s",
                success=False,
                return_code=-1,
            )
        except Exception as e:
            logger.error(f"CodeRunner: run_tests failed: {e}")
            return TestResult(
                output="",
                errors=str(e),
                success=False,
                return_code=-1,
            )

    def _parse_pytest_output(self, output: str) -> dict:
        """Parse pytest summary line for test counts.

        Args:
            output: Full pytest stdout string.

        Returns:
            Dict with passed, failed, errors, skipped counts.
        """
        import re
        counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}

        # Match "3 passed, 1 failed, 2 errors, 1 skipped"
        pattern = re.compile(r"(\d+)\s+(passed|failed|error|skipped)")
        for match in pattern.finditer(output):
            count = int(match.group(1))
            kind = match.group(2)
            if kind == "passed":
                counts["passed"] = count
            elif kind == "failed":
                counts["failed"] = count
            elif kind == "error":
                counts["errors"] = count
            elif kind == "skipped":
                counts["skipped"] = count

        return counts

    def _find_test_files(self, test_path: str) -> List[str]:
        """Find all test files under a path.

        Args:
            test_path: Relative path to search.

        Returns:
            List of test file relative paths.
        """
        full_path = self.workspace_dir / test_path
        if not full_path.exists():
            return []
        return [
            str(p.relative_to(self.workspace_dir))
            for p in full_path.rglob("test_*.py")
        ]
