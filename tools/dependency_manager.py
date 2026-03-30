"""Dependency Manager - Install and verify Python/Node dependencies.

Provides a safe interface for installing packages using pip or npm,
checking installation status, and reading installed package lists.
"""

import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class DependencyManager:
    """Manages package dependencies for Python and Node.js projects.

    Uses subprocess to invoke pip and npm. Validates package names
    to prevent command injection before executing install commands.

    Attributes:
        workspace_dir: Default working directory.
        python_executable: Path to the Python interpreter.
    """

    def __init__(self, config: dict):
        """Initialize the DependencyManager.

        Args:
            config: Application config dict. Uses 'workspace_dir'.
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()
        self.python_executable = sys.executable

    def install_package(
        self,
        package: str,
        manager: str = "pip",
        cwd: Optional[str] = None,
    ) -> bool:
        """Install a single package using pip or npm.

        Args:
            package: Package name (e.g. 'fastapi', 'react').
                     Version specifiers are allowed (e.g. 'fastapi>=0.110.0').
            manager: Package manager to use ('pip' or 'npm').
            cwd: Working directory for npm installs.

        Returns:
            True if installation succeeded, False otherwise.
        """
        if not self._validate_package_name(package):
            logger.error(f"DependencyManager: Invalid package name: '{package}'")
            return False

        if manager == "pip":
            return self._pip_install(package)
        elif manager == "npm":
            return self._npm_install(package, cwd=cwd)
        else:
            logger.error(f"DependencyManager: Unknown package manager: '{manager}'")
            return False

    def install_from_file(
        self,
        requirements_file: str,
        manager: str = "pip",
    ) -> bool:
        """Install all packages from a requirements file.

        Args:
            requirements_file: Path to the requirements file
                               (relative to workspace for pip,
                                relative to workspace for npm package.json dir).
            manager: 'pip' for requirements.txt, 'npm' for package.json.

        Returns:
            True if all packages installed successfully.
        """
        full_path = self.workspace_dir / requirements_file

        if not full_path.exists():
            logger.error(f"DependencyManager: Requirements file not found: {requirements_file}")
            return False

        if manager == "pip":
            return self._pip_install_from_file(str(full_path))
        elif manager == "npm":
            return self._npm_install_all(str(full_path.parent))
        else:
            logger.error(f"DependencyManager: Unknown manager: '{manager}'")
            return False

    def check_installed(self, package: str, manager: str = "pip") -> bool:
        """Check if a package is currently installed.

        For pip: uses importlib.util.find_spec.
        For npm: checks node_modules directory.

        Args:
            package: Package name to check.
            manager: 'pip' or 'npm'.

        Returns:
            True if the package appears to be installed.
        """
        if manager == "pip":
            import importlib.util
            # Normalize package name: replace hyphens with underscores
            module_name = package.split(">=")[0].split("==")[0].split("[")[0]
            module_name = module_name.replace("-", "_").lower()
            spec = importlib.util.find_spec(module_name)
            return spec is not None
        elif manager == "npm":
            node_modules = self.workspace_dir / "node_modules" / package
            return node_modules.exists()
        return False

    def get_installed_packages(self, manager: str = "pip") -> List[str]:
        """Get a list of installed packages.

        Args:
            manager: 'pip' returns pip freeze output lines.
                     'npm' returns top-level package names.

        Returns:
            List of package strings (name==version for pip).
        """
        if manager == "pip":
            return self._pip_list()
        elif manager == "npm":
            return self._npm_list()
        return []

    # ── Private pip helpers ──────────────────────────────────────────────────

    def _pip_install(self, package: str) -> bool:
        """Run pip install for a single package.

        Args:
            package: Package name/version specifier.

        Returns:
            True on success.
        """
        cmd = [self.python_executable, "-m", "pip", "install", package, "--quiet"]
        logger.info(f"DependencyManager: pip install {package}")
        return self._run_subprocess(cmd)

    def _pip_install_from_file(self, file_path: str) -> bool:
        """Run pip install -r for a requirements file.

        Args:
            file_path: Absolute path to requirements file.

        Returns:
            True on success.
        """
        cmd = [
            self.python_executable, "-m", "pip", "install",
            "-r", file_path, "--quiet",
        ]
        logger.info(f"DependencyManager: pip install -r {file_path}")
        return self._run_subprocess(cmd)

    def _pip_list(self) -> List[str]:
        """Return pip freeze output as a list of strings."""
        try:
            result = subprocess.run(
                [self.python_executable, "-m", "pip", "freeze"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                return [line.strip() for line in result.stdout.splitlines() if line.strip()]
        except Exception as e:
            logger.error(f"DependencyManager: pip list failed: {e}")
        return []

    # ── Private npm helpers ──────────────────────────────────────────────────

    def _npm_install(self, package: str, cwd: Optional[str] = None) -> bool:
        """Run npm install for a single package.

        Args:
            package: npm package name.
            cwd: Working directory.

        Returns:
            True on success.
        """
        effective_cwd = cwd or str(self.workspace_dir)
        cmd = ["npm", "install", package, "--save"]
        logger.info(f"DependencyManager: npm install {package}")
        return self._run_subprocess(cmd, cwd=effective_cwd)

    def _npm_install_all(self, cwd: str) -> bool:
        """Run npm install (all packages from package.json).

        Args:
            cwd: Directory containing package.json.

        Returns:
            True on success.
        """
        cmd = ["npm", "install"]
        logger.info(f"DependencyManager: npm install in {cwd}")
        return self._run_subprocess(cmd, cwd=cwd)

    def _npm_list(self) -> List[str]:
        """Return top-level npm package names."""
        try:
            result = subprocess.run(
                ["npm", "list", "--depth=0", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=str(self.workspace_dir),
            )
            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)
                deps = data.get("dependencies", {})
                return list(deps.keys())
        except Exception as e:
            logger.error(f"DependencyManager: npm list failed: {e}")
        return []

    # ── Utilities ────────────────────────────────────────────────────────────

    def _run_subprocess(self, cmd: List[str], cwd: Optional[str] = None) -> bool:
        """Execute a subprocess command and return success status.

        Args:
            cmd: Command list.
            cwd: Working directory.

        Returns:
            True if exit code is 0.
        """
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=cwd or str(self.workspace_dir),
            )
            if result.returncode != 0:
                logger.warning(
                    f"DependencyManager: Command failed (rc={result.returncode}): "
                    f"{' '.join(cmd)}\n  {result.stderr[:300]}"
                )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            logger.error(f"DependencyManager: Timeout running {' '.join(cmd)}")
            return False
        except Exception as e:
            logger.error(f"DependencyManager: Error running {' '.join(cmd)}: {e}")
            return False

    @staticmethod
    def _validate_package_name(package: str) -> bool:
        """Validate a package name to prevent command injection.

        Allows letters, digits, hyphens, underscores, dots, slashes (for
        npm scoped packages), brackets (for pip extras), and version specifiers.

        Args:
            package: Package name string.

        Returns:
            True if the name is safe.
        """
        import re
        # Allow: alphanumeric, -, _, ., @, /, [, ], >, <, =, !
        return bool(re.match(r"^[a-zA-Z0-9\-_\.\@\/\[\]>=<!,~\^]+$", package))
