"""Shell Tool - Secure command execution with whitelist enforcement.

Provides sandboxed shell command execution for agents. Only commands
whose base executable matches the security whitelist are permitted.
"""

import logging
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_WHITELIST = [
    "pip", "npm", "pytest", "docker", "git",
    "python", "python3", "node", "npx", "yarn",
]

_DEFAULT_TIMEOUT = 120  # seconds


@dataclass
class ShellResult:
    """Result of a shell command execution.

    Attributes:
        stdout: Standard output from the command.
        stderr: Standard error from the command.
        return_code: Process exit code (0 = success).
        success: True if return_code is 0.
        command: The command that was executed.
    """

    stdout: str
    stderr: str
    return_code: int
    success: bool
    command: str

    def __repr__(self) -> str:
        return (
            f"ShellResult(success={self.success}, "
            f"rc={self.return_code}, "
            f"stdout_len={len(self.stdout)})"
        )


class ShellTool:
    """Executes shell commands with security whitelist enforcement.

    Only commands whose first token (the executable) appears in the
    configured whitelist are executed. All other commands are rejected
    with a PermissionError.

    Attributes:
        workspace_dir: Default CWD for commands.
        allowed_commands: Whitelist of permitted executable names.
        max_timeout: Maximum allowed command timeout in seconds.
    """

    def __init__(self, config: dict):
        """Initialize the ShellTool with security configuration.

        Args:
            config: Application config dict. Reads:
                - workspace_dir: Default working directory
                - security.allowed_commands: Whitelist of executables
                - security.max_command_timeout: Max timeout seconds
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()
        security = config.get("security", {})
        self.allowed_commands: List[str] = security.get("allowed_commands", _DEFAULT_WHITELIST)
        self.max_timeout: int = int(security.get("max_command_timeout", _DEFAULT_TIMEOUT))
        logger.debug(f"ShellTool: whitelist={self.allowed_commands}")

    def validate_command(self, command: str) -> bool:
        """Check if a command is permitted by the security whitelist.

        Extracts the executable name from the command string and checks
        it against the whitelist. Handles quoted arguments correctly.

        Args:
            command: Shell command string to validate.

        Returns:
            True if the command is permitted.
        """
        try:
            tokens = shlex.split(command)
        except ValueError:
            return False

        if not tokens:
            return False

        # Get the base executable name (strip path components)
        executable = Path(tokens[0]).name
        is_allowed = executable in self.allowed_commands

        if not is_allowed:
            logger.warning(f"ShellTool: Blocked command '{executable}' (not in whitelist)")

        return is_allowed

    def run_command(
        self,
        command: str,
        cwd: Optional[str] = None,
        timeout: Optional[int] = None,
        env: Optional[dict] = None,
    ) -> ShellResult:
        """Execute a whitelisted shell command.

        Args:
            command: Shell command string to execute.
            cwd: Working directory. Defaults to workspace_dir.
            timeout: Timeout in seconds. Capped at max_timeout.
            env: Optional environment variable overrides.

        Returns:
            ShellResult with stdout, stderr, return_code, success.

        Raises:
            PermissionError: If command is not in whitelist.
        """
        if not self.validate_command(command):
            raise PermissionError(
                f"ShellTool: Command not allowed: '{command}'. "
                f"Permitted executables: {self.allowed_commands}"
            )

        effective_cwd = str(cwd) if cwd else str(self.workspace_dir)
        effective_timeout = min(timeout or self.max_timeout, self.max_timeout)

        logger.info(f"ShellTool: Running: {command} (cwd={effective_cwd}, timeout={effective_timeout}s)")

        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=effective_cwd,
                timeout=effective_timeout,
                env=env,
            )

            shell_result = ShellResult(
                stdout=result.stdout or "",
                stderr=result.stderr or "",
                return_code=result.returncode,
                success=result.returncode == 0,
                command=command,
            )

            if shell_result.success:
                logger.debug(f"ShellTool: Command succeeded: {command[:60]}")
            else:
                logger.warning(
                    f"ShellTool: Command failed (rc={result.returncode}): {command[:60]}\n"
                    f"  stderr: {result.stderr[:200]}"
                )

            return shell_result

        except subprocess.TimeoutExpired:
            logger.error(f"ShellTool: Timeout after {effective_timeout}s: {command}")
            return ShellResult(
                stdout="",
                stderr=f"Command timed out after {effective_timeout} seconds.",
                return_code=-1,
                success=False,
                command=command,
            )
        except Exception as e:
            logger.error(f"ShellTool: Unexpected error running '{command}': {e}")
            return ShellResult(
                stdout="",
                stderr=str(e),
                return_code=-1,
                success=False,
                command=command,
            )

    def run_in_workspace(self, command: str, timeout: Optional[int] = None) -> ShellResult:
        """Convenience method to run a command in the workspace directory.

        Args:
            command: Shell command to execute.
            timeout: Optional timeout override.

        Returns:
            ShellResult from executing the command.
        """
        return self.run_command(command, cwd=str(self.workspace_dir), timeout=timeout)
