"""Git Tool - Git repository management using GitPython.

Provides a clean interface for initializing repos, staging files,
committing, branching, and pushing within the workspace.
"""

import logging
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

try:
    import git
    from git import Repo, InvalidGitRepositoryError, GitCommandError
    _HAS_GITPYTHON = True
except ImportError:
    _HAS_GITPYTHON = False
    logger.warning("GitTool: gitpython not installed. Git operations will be unavailable.")


class GitTool:
    """Manages Git operations for workspace repositories.

    Uses GitPython for all Git interactions. Falls back gracefully
    if GitPython is not installed.

    Attributes:
        workspace_dir: Root directory for workspace repositories.
    """

    def __init__(self, config: dict):
        """Initialize the GitTool.

        Args:
            config: Application config dict. Uses 'workspace_dir'.
        """
        self.workspace_dir = Path(config.get("workspace_dir", "workspace")).resolve()

    def init_repo(self, path: str = ".") -> Optional[object]:
        """Initialize a new Git repository at the given path.

        If a repo already exists at that path, returns the existing one.

        Args:
            path: Relative path within workspace to initialize repo.

        Returns:
            GitPython Repo object, or None if gitpython is unavailable.
        """
        if not _HAS_GITPYTHON:
            logger.error("GitTool: gitpython not available.")
            return None

        target = self.workspace_dir / path
        target.mkdir(parents=True, exist_ok=True)

        try:
            repo = Repo(str(target))
            logger.info(f"GitTool: Found existing repo at {target}")
            return repo
        except InvalidGitRepositoryError:
            pass

        repo = Repo.init(str(target))
        logger.info(f"GitTool: Initialized new repo at {target}")

        # Create a default .gitignore
        gitignore_content = (
            "__pycache__/\n"
            "*.pyc\n"
            "*.pyo\n"
            ".env\n"
            "*.egg-info/\n"
            "dist/\n"
            "build/\n"
            ".venv/\n"
            "venv/\n"
            "node_modules/\n"
            ".DS_Store\n"
            "*.log\n"
        )
        gitignore_path = target / ".gitignore"
        gitignore_path.write_text(gitignore_content)

        return repo

    def add_files(self, files: List[str], repo_path: str = ".") -> bool:
        """Stage files for commit.

        Args:
            files: List of file paths to stage (relative to repo root).
                   Use ['.'] to stage all changes.
            repo_path: Path to the repository within workspace.

        Returns:
            True on success, False on error.
        """
        if not _HAS_GITPYTHON:
            return False

        try:
            repo = self._get_repo(repo_path)
            repo.index.add(files)
            logger.debug(f"GitTool: Staged {len(files)} file(s)")
            return True
        except Exception as e:
            logger.error(f"GitTool: Failed to stage files: {e}")
            return False

    def commit(self, message: str, files: Optional[List[str]] = None, repo_path: str = ".") -> str:
        """Stage files and create a commit.

        Args:
            message: Commit message.
            files: List of files to stage. If None, stages all changes.
            repo_path: Path to the repository within workspace.

        Returns:
            Commit SHA hex string on success, empty string on failure.
        """
        if not _HAS_GITPYTHON:
            return ""

        try:
            repo = self._get_repo(repo_path)

            if files is None:
                repo.git.add(A=True)
            else:
                repo.index.add(files)

            if not repo.index.diff("HEAD") and not repo.untracked_files:
                logger.info("GitTool: Nothing to commit.")
                return ""

            commit_obj = repo.index.commit(message)
            sha = commit_obj.hexsha[:8]
            logger.info(f"GitTool: Committed {sha}: {message[:60]}")
            return commit_obj.hexsha

        except Exception as e:
            logger.error(f"GitTool: Commit failed: {e}")
            return ""

    def create_branch(self, name: str, repo_path: str = ".") -> bool:
        """Create and checkout a new branch.

        Args:
            name: Branch name.
            repo_path: Path to the repository within workspace.

        Returns:
            True on success.
        """
        if not _HAS_GITPYTHON:
            return False

        try:
            repo = self._get_repo(repo_path)
            new_branch = repo.create_head(name)
            new_branch.checkout()
            logger.info(f"GitTool: Created and checked out branch '{name}'")
            return True
        except Exception as e:
            logger.error(f"GitTool: Failed to create branch '{name}': {e}")
            return False

    def push(self, remote: str = "origin", branch: str = "main", repo_path: str = ".") -> bool:
        """Push a branch to a remote.

        Args:
            remote: Remote name (default: 'origin').
            branch: Branch to push (default: 'main').
            repo_path: Path to the repository within workspace.

        Returns:
            True on success.
        """
        if not _HAS_GITPYTHON:
            return False

        try:
            repo = self._get_repo(repo_path)
            origin = repo.remote(remote)
            origin.push(refspec=f"{branch}:{branch}")
            logger.info(f"GitTool: Pushed {branch} to {remote}")
            return True
        except Exception as e:
            logger.error(f"GitTool: Push failed: {e}")
            return False

    def get_status(self, repo_path: str = ".") -> dict:
        """Get the current repository status.

        Args:
            repo_path: Path to the repository within workspace.

        Returns:
            Dict with keys: branch, staged, unstaged, untracked, is_dirty.
        """
        if not _HAS_GITPYTHON:
            return {"error": "gitpython not available"}

        try:
            repo = self._get_repo(repo_path)

            staged = [item.a_path for item in repo.index.diff("HEAD")]
            unstaged = [item.a_path for item in repo.index.diff(None)]
            untracked = list(repo.untracked_files)

            try:
                branch = repo.active_branch.name
            except TypeError:
                branch = "HEAD detached"

            return {
                "branch": branch,
                "staged": staged,
                "unstaged": unstaged,
                "untracked": untracked,
                "is_dirty": repo.is_dirty(untracked_files=True),
                "commit_count": len(list(repo.iter_commits(max_count=100))),
            }
        except Exception as e:
            logger.error(f"GitTool: get_status failed: {e}")
            return {"error": str(e)}

    def get_log(self, repo_path: str = ".", max_commits: int = 10) -> List[dict]:
        """Get recent commit history.

        Args:
            repo_path: Path to the repository.
            max_commits: Maximum number of commits to return.

        Returns:
            List of commit dicts with sha, message, author, date.
        """
        if not _HAS_GITPYTHON:
            return []

        try:
            repo = self._get_repo(repo_path)
            commits = []
            for c in repo.iter_commits(max_count=max_commits):
                commits.append({
                    "sha": c.hexsha[:8],
                    "message": c.message.strip()[:80],
                    "author": str(c.author),
                    "date": c.committed_datetime.isoformat(),
                })
            return commits
        except Exception as e:
            logger.error(f"GitTool: get_log failed: {e}")
            return []

    def _get_repo(self, path: str) -> object:
        """Get a Repo object for the given path.

        Args:
            path: Relative path within workspace.

        Returns:
            GitPython Repo object.

        Raises:
            InvalidGitRepositoryError: If not a git repo.
        """
        target = self.workspace_dir / path
        return Repo(str(target))
