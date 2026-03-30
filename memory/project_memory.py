"""Project Memory - Persistent storage for project state, files, and task results.

Tracks all files created, task outcomes, and project metadata across
the entire pipeline run. Saves/loads from a JSON file in the workspace.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_MEMORY_FILENAME = ".project_memory.json"


class ProjectMemory:
    """Stores and persists project state throughout the pipeline run.

    Maintains an in-memory store of:
    - Files created (path, description, agent, timestamp)
    - Task results (task_id, success, files, output, errors)
    - Project metadata (name, description, start time, etc.)

    All data is persisted to a JSON file in the workspace directory.

    Attributes:
        workspace_dir: Root workspace directory path.
        _data: Internal state dictionary.
    """

    def __init__(self, config: dict):
        """Initialize ProjectMemory.

        Args:
            config: Application config dict. Uses 'workspace_dir'.
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self._memory_path = self.workspace_dir / _MEMORY_FILENAME
        self._data: Dict[str, Any] = self._empty_state()

    def _empty_state(self) -> Dict[str, Any]:
        """Return the default empty state dictionary.

        Returns:
            Empty state dict with all expected top-level keys.
        """
        return {
            "project_name": "",
            "project_description": "",
            "start_time": datetime.utcnow().isoformat(),
            "last_updated": datetime.utcnow().isoformat(),
            "tech_stack": [],
            "files": [],
            "task_results": {},
            "statistics": {
                "total_tasks": 0,
                "succeeded_tasks": 0,
                "failed_tasks": 0,
                "total_files_created": 0,
            },
        }

    def set_project_info(
        self,
        name: str,
        description: str,
        tech_stack: Optional[List[str]] = None,
    ) -> None:
        """Set top-level project metadata.

        Args:
            name: Project name string.
            description: Short project description.
            tech_stack: List of technologies used.
        """
        self._data["project_name"] = name
        self._data["project_description"] = description
        self._data["tech_stack"] = tech_stack or []
        self._data["last_updated"] = datetime.utcnow().isoformat()

    def add_file(
        self,
        path: str,
        description: str,
        agent: str,
    ) -> None:
        """Record a file that was created in the workspace.

        Args:
            path: Relative file path within workspace.
            description: Human-readable description of the file's purpose.
            agent: Name of the agent that created the file.
        """
        entry = {
            "path": path,
            "description": description,
            "agent": agent,
            "created_at": datetime.utcnow().isoformat(),
        }
        # Avoid duplicates
        existing_paths = {f["path"] for f in self._data["files"]}
        if path not in existing_paths:
            self._data["files"].append(entry)
            self._data["statistics"]["total_files_created"] += 1
        self._data["last_updated"] = datetime.utcnow().isoformat()

    def add_task_result(self, task_id: str, result: Dict[str, Any]) -> None:
        """Record the result of a completed task.

        Args:
            task_id: Task identifier string (e.g. 'T001').
            result: Dict with keys: success, files_created, output, errors, agent.
        """
        result["recorded_at"] = datetime.utcnow().isoformat()
        self._data["task_results"][task_id] = result

        # Update statistics
        stats = self._data["statistics"]
        stats["total_tasks"] += 1
        if result.get("success"):
            stats["succeeded_tasks"] += 1
        else:
            stats["failed_tasks"] += 1

        self._data["last_updated"] = datetime.utcnow().isoformat()

    def get_task_result(self, task_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve the stored result for a specific task.

        Args:
            task_id: Task identifier string.

        Returns:
            Result dict or None if not found.
        """
        return self._data["task_results"].get(task_id)

    def get_project_structure(self) -> Dict[str, Any]:
        """Return the full project state including all files.

        Returns:
            Dict with project name, description, tech_stack, files, statistics.
        """
        return {
            "project_name": self._data["project_name"],
            "project_description": self._data["project_description"],
            "tech_stack": self._data["tech_stack"],
            "files": self._data["files"],
            "statistics": self._data["statistics"],
        }

    def get_summary(self) -> str:
        """Return a human-readable project summary string.

        Returns:
            Multi-line summary string, or empty string if no project loaded.
        """
        if not self._data["project_name"]:
            return ""

        stats = self._data["statistics"]
        lines = [
            f"Project: {self._data['project_name']}",
            f"Description: {self._data['project_description']}",
            f"Tech stack: {', '.join(self._data['tech_stack']) or 'not set'}",
            f"Started: {self._data['start_time']}",
            f"Last updated: {self._data['last_updated']}",
            "",
            f"Tasks completed: {stats['succeeded_tasks']}/{stats['total_tasks']}",
            f"Files created: {stats['total_files_created']}",
        ]

        if self._data["files"]:
            lines.append(f"\nSample files created:")
            for f in self._data["files"][:8]:
                lines.append(f"  [{f['agent']}] {f['path']}")
            if len(self._data["files"]) > 8:
                lines.append(f"  ... and {len(self._data['files']) - 8} more")

        return "\n".join(lines)

    def get_files_by_agent(self, agent: str) -> List[Dict[str, Any]]:
        """Return all files created by a specific agent.

        Args:
            agent: Agent name to filter by.

        Returns:
            List of file entry dicts.
        """
        return [f for f in self._data["files"] if f.get("agent") == agent]

    def save_to_disk(self) -> bool:
        """Persist current state to the JSON memory file.

        Returns:
            True on success, False on error.
        """
        try:
            self._data["last_updated"] = datetime.utcnow().isoformat()
            with open(self._memory_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
            logger.info(f"ProjectMemory: Saved to {self._memory_path}")
            return True
        except Exception as e:
            logger.error(f"ProjectMemory: Failed to save: {e}")
            return False

    def load_from_disk(self) -> bool:
        """Load state from the JSON memory file if it exists.

        Returns:
            True if loaded successfully, False if file not found or error.
        """
        if not self._memory_path.exists():
            logger.info("ProjectMemory: No saved state found.")
            return False

        try:
            with open(self._memory_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            # Merge loaded data, preserving defaults for missing keys
            self._data = {**self._empty_state(), **loaded}
            logger.info(f"ProjectMemory: Loaded from {self._memory_path}")
            return True
        except Exception as e:
            logger.error(f"ProjectMemory: Failed to load: {e}")
            return False

    def clear(self) -> None:
        """Reset in-memory state to empty. Does not delete the file."""
        self._data = self._empty_state()

    def __repr__(self) -> str:
        stats = self._data["statistics"]
        return (
            f"ProjectMemory(project='{self._data['project_name']}', "
            f"files={stats['total_files_created']}, "
            f"tasks={stats['total_tasks']})"
        )
