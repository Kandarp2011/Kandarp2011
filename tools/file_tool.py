"""File Tool - Safe file system operations within the workspace.

All operations are sandboxed to the configured workspace directory
to prevent agents from reading or writing outside the project.
"""

import logging
import shutil
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


class FileTool:
    """Provides sandboxed file system operations for agents.

    All paths are resolved relative to the configured workspace_dir.
    Attempts to escape the workspace (via ../.. paths) are rejected.

    Attributes:
        workspace_dir: Absolute path to the workspace root directory.
    """

    def __init__(self, config: dict):
        """Initialize FileTool with workspace configuration.

        Args:
            config: Application config dict. Uses 'workspace_dir' key.
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        logger.debug(f"FileTool: workspace at {self.workspace_dir}")

    def _safe_path(self, relative_path: str) -> Path:
        """Resolve a path relative to workspace_dir, rejecting escapes.

        Args:
            relative_path: Relative file path string.

        Returns:
            Resolved absolute Path within workspace.

        Raises:
            PermissionError: If path resolves outside workspace_dir.
        """
        target = (self.workspace_dir / relative_path).resolve()
        if not str(target).startswith(str(self.workspace_dir)):
            raise PermissionError(
                f"FileTool: Path '{relative_path}' resolves outside workspace: {target}"
            )
        return target

    def read_file(self, path: str) -> str:
        """Read and return the content of a workspace file.

        Args:
            path: Relative path to the file within workspace.

        Returns:
            File content as a string.

        Raises:
            FileNotFoundError: If the file does not exist.
            PermissionError: If path is outside workspace.
        """
        target = self._safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"FileTool: File not found: {path}")
        content = target.read_text(encoding="utf-8")
        logger.debug(f"FileTool: read {path} ({len(content)} chars)")
        return content

    def write_file(self, path: str, content: str) -> bool:
        """Write content to a file, creating parent directories as needed.

        Args:
            path: Relative path within workspace.
            content: Text content to write.

        Returns:
            True on success, False on error.
        """
        try:
            target = self._safe_path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            logger.debug(f"FileTool: wrote {path} ({len(content)} chars)")
            return True
        except PermissionError as e:
            logger.error(f"FileTool: Permission denied: {e}")
            return False
        except Exception as e:
            logger.error(f"FileTool: Failed to write {path}: {e}")
            return False

    def edit_file(self, path: str, old_content: str, new_content: str) -> bool:
        """Replace a specific substring in a file.

        Reads the file, replaces the first occurrence of old_content
        with new_content, and writes it back.

        Args:
            path: Relative path within workspace.
            old_content: The exact string to find and replace.
            new_content: The replacement string.

        Returns:
            True if the replacement was made, False otherwise.
        """
        try:
            current = self.read_file(path)
            if old_content not in current:
                logger.warning(f"FileTool: edit_file - old_content not found in {path}")
                return False
            updated = current.replace(old_content, new_content, 1)
            return self.write_file(path, updated)
        except FileNotFoundError:
            logger.error(f"FileTool: edit_file - file not found: {path}")
            return False

    def list_files(self, directory: str = ".") -> List[str]:
        """List all files recursively under a directory in the workspace.

        Args:
            directory: Relative path to the directory. Defaults to workspace root.

        Returns:
            List of relative file paths (strings).
        """
        try:
            target = self._safe_path(directory)
            if not target.exists() or not target.is_dir():
                logger.warning(f"FileTool: Directory not found: {directory}")
                return []

            files = []
            for p in target.rglob("*"):
                if p.is_file() and "__pycache__" not in str(p):
                    rel = p.relative_to(self.workspace_dir)
                    files.append(str(rel))

            return sorted(files)
        except PermissionError as e:
            logger.error(f"FileTool: {e}")
            return []

    def create_directory(self, path: str) -> bool:
        """Create a directory (and parents) within the workspace.

        Args:
            path: Relative path of the directory to create.

        Returns:
            True on success, False on error.
        """
        try:
            target = self._safe_path(path)
            target.mkdir(parents=True, exist_ok=True)
            logger.debug(f"FileTool: created directory {path}")
            return True
        except Exception as e:
            logger.error(f"FileTool: Failed to create directory {path}: {e}")
            return False

    def delete_file(self, path: str) -> bool:
        """Delete a file from the workspace.

        Args:
            path: Relative path to the file to delete.

        Returns:
            True if deleted, False if file not found or error.
        """
        try:
            target = self._safe_path(path)
            if target.is_file():
                target.unlink()
                logger.debug(f"FileTool: deleted {path}")
                return True
            elif target.is_dir():
                shutil.rmtree(target)
                logger.debug(f"FileTool: deleted directory {path}")
                return True
            else:
                logger.warning(f"FileTool: delete_file - not found: {path}")
                return False
        except Exception as e:
            logger.error(f"FileTool: Failed to delete {path}: {e}")
            return False

    def file_exists(self, path: str) -> bool:
        """Check if a file exists in the workspace.

        Args:
            path: Relative path to check.

        Returns:
            True if file exists.
        """
        try:
            target = self._safe_path(path)
            return target.exists()
        except PermissionError:
            return False

    def get_file_size(self, path: str) -> Optional[int]:
        """Get the size in bytes of a workspace file.

        Args:
            path: Relative path within workspace.

        Returns:
            File size in bytes, or None if file not found.
        """
        try:
            target = self._safe_path(path)
            if target.exists():
                return target.stat().st_size
            return None
        except Exception:
            return None
