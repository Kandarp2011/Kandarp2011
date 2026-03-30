"""Executor - Runs the execution plan produced by the Planner.

The Executor takes batches of tasks from the ExecutionPlan and runs them,
in parallel where possible. It handles retries, error isolation, progress
reporting, and fires events on the EventBus.
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

from rich.console import Console
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    TimeElapsedColumn,
)

from orchestrator.planner import ExecutionPlan, ExecutionBatch
from orchestrator.ceo import Task
from orchestrator.event_bus import EventBus, EventType

console = Console()
logger = logging.getLogger(__name__)

# Mapping from agent name string to agent class
_AGENT_REGISTRY: Dict[str, str] = {
    "backend_agent": "agents.backend_agent.BackendAgent",
    "ui_agent": "agents.ui_agent.UIAgent",
    "devops_agent": "agents.devops_agent.DevOpsAgent",
    "qa_agent": "agents.qa_agent.QAAgent",
    "docs_agent": "agents.docs_agent.DocsAgent",
    "security_agent": "agents.security_agent.SecurityAgent",
}


def _import_agent_class(dotted_path: str):
    """Dynamically import an agent class by its dotted module path.

    Args:
        dotted_path: e.g. 'agents.backend_agent.BackendAgent'

    Returns:
        The agent class.
    """
    module_path, class_name = dotted_path.rsplit(".", 1)
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


class Executor:
    """Async executor that runs agent tasks from an ExecutionPlan.

    Features:
    - Parallel execution within each batch using asyncio.gather
    - Per-task retry with exponential backoff
    - Rich progress bar
    - Event bus integration
    - Error isolation: one failing task does not abort the pipeline
    """

    def __init__(
        self,
        config: dict,
        llm_router,
        project_memory,
        event_bus: Optional[EventBus] = None,
    ):
        """Initialize the Executor.

        Args:
            config: Application configuration dict.
            llm_router: LLMRouter instance shared by all agents.
            project_memory: ProjectMemory instance for persisting results.
            event_bus: Optional EventBus for publishing events.
        """
        self.config = config
        self.llm_router = llm_router
        self.project_memory = project_memory
        self.event_bus = event_bus or EventBus()
        self.max_retries = config.get("max_retries", 3)
        self.workspace_dir = Path(config.get("workspace_dir", "workspace"))
        self._setup_logging()

    def _setup_logging(self):
        """Configure file-based logging for execution records."""
        log_dir = self.workspace_dir / ".logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "execution.log"
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.setLevel(logging.DEBUG)
        if not logger.handlers:
            logger.addHandler(file_handler)

    async def execute(self, execution_plan: ExecutionPlan, project_plan=None) -> List[Dict[str, Any]]:
        """Execute all batches from the execution plan.

        Args:
            execution_plan: The ExecutionPlan from the Planner.
            project_plan: Original ProjectPlan (for metadata).

        Returns:
            List of result dicts, one per task.
        """
        all_results: List[Dict[str, Any]] = []
        total_tasks = execution_plan.total_tasks

        await self.event_bus.publish(EventType.PLAN_CREATED, {
            "total_tasks": total_tasks,
            "batches": len(execution_plan.ordered_batches),
        })

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=False,
        ) as progress:
            overall = progress.add_task("[cyan]Overall progress", total=total_tasks)

            for batch in execution_plan.ordered_batches:
                console.print(
                    f"\n[bold blue]Batch {batch.batch_number}:[/bold blue] "
                    f"Running {len(batch.tasks)} task(s) in parallel"
                )

                batch_results = await self._run_batch(batch, progress, overall)
                all_results.extend(batch_results)

                # Update overall progress
                progress.advance(overall, len(batch.tasks))

        await self.event_bus.publish(EventType.PROJECT_COMPLETE, {
            "total_tasks": total_tasks,
            "succeeded": sum(1 for r in all_results if r.get("success")),
            "failed": sum(1 for r in all_results if not r.get("success")),
        })

        return all_results

    async def _run_batch(
        self,
        batch: ExecutionBatch,
        progress: Progress,
        overall_task,
    ) -> List[Dict[str, Any]]:
        """Run all tasks in a batch concurrently.

        Args:
            batch: The ExecutionBatch to run.
            progress: Rich Progress instance.
            overall_task: Progress task ID for overall tracking.

        Returns:
            List of result dicts for this batch.
        """
        coroutines = [
            self._run_task_with_retry(task, progress)
            for task in batch.tasks
        ]
        results = await asyncio.gather(*coroutines, return_exceptions=True)

        batch_results = []
        for task, result in zip(batch.tasks, results):
            if isinstance(result, Exception):
                batch_results.append({
                    "task_id": task.id,
                    "agent": task.agent,
                    "success": False,
                    "files_created": [],
                    "output": "",
                    "errors": [str(result)],
                })
            else:
                batch_results.append(result)

        return batch_results

    async def _run_task_with_retry(self, task: Task, progress: Progress) -> Dict[str, Any]:
        """Execute a single task with retry logic.

        Args:
            task: The Task to execute.
            progress: Rich Progress instance for per-task tracking.

        Returns:
            Result dict with success, files_created, output, errors fields.
        """
        task_progress = progress.add_task(
            f"[yellow]{task.agent}[/yellow]: {task.task[:60]}",
            total=self.max_retries,
        )

        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                await self.event_bus.publish(EventType.TASK_STARTED, {
                    "task_id": task.id,
                    "agent": task.agent,
                    "attempt": attempt,
                })

                result = await self._execute_task(task)

                progress.update(task_progress, completed=self.max_retries,
                                description=f"[green]{task.agent}[/green]: {task.task[:50]} [green]done[/green]")

                await self.event_bus.publish(EventType.TASK_COMPLETED, {
                    "task_id": task.id,
                    "agent": task.agent,
                    "files_created": result.files_created,
                })

                # Persist to project memory
                self.project_memory.add_task_result(task.id, {
                    "success": result.success,
                    "files_created": result.files_created,
                    "output": result.output,
                    "errors": result.errors,
                    "agent": task.agent,
                })
                for f in result.files_created:
                    self.project_memory.add_file(f, task.task, task.agent)

                logger.info(f"Task {task.id} ({task.agent}) succeeded on attempt {attempt}")

                return {
                    "task_id": task.id,
                    "agent": task.agent,
                    "success": result.success,
                    "files_created": result.files_created,
                    "output": result.output,
                    "errors": result.errors,
                }

            except Exception as e:
                last_error = e
                logger.warning(f"Task {task.id} attempt {attempt} failed: {e}")
                progress.advance(task_progress, 1)

                if attempt < self.max_retries:
                    backoff = 2 ** (attempt - 1)
                    console.print(
                        f"  [yellow]Retry {attempt}/{self.max_retries - 1}[/yellow] for {task.id} "
                        f"in {backoff}s: {str(e)[:80]}"
                    )
                    await asyncio.sleep(backoff)

        # All retries exhausted
        progress.update(task_progress, completed=self.max_retries,
                        description=f"[red]{task.agent}[/red]: {task.task[:50]} [red]FAILED[/red]")

        await self.event_bus.publish(EventType.TASK_FAILED, {
            "task_id": task.id,
            "agent": task.agent,
            "error": str(last_error),
        })
        logger.error(f"Task {task.id} ({task.agent}) failed after {self.max_retries} attempts: {last_error}")

        return {
            "task_id": task.id,
            "agent": task.agent,
            "success": False,
            "files_created": [],
            "output": "",
            "errors": [str(last_error)],
        }

    async def _execute_task(self, task: Task):
        """Instantiate the correct agent and execute the task.

        Args:
            task: Task to execute.

        Returns:
            AgentResult from the agent.

        Raises:
            ValueError: If agent type is unknown.
            RuntimeError: If agent execution raises an unhandled exception.
        """
        agent_path = _AGENT_REGISTRY.get(task.agent)
        if not agent_path:
            raise ValueError(f"Unknown agent type: '{task.agent}'")

        AgentClass = _import_agent_class(agent_path)

        from tools.file_tool import FileTool
        from tools.shell_tool import ShellTool
        from tools.code_runner import CodeRunner
        from memory.conversation_memory import ConversationMemory

        file_tool = FileTool(self.config)
        shell_tool = ShellTool(self.config)
        code_runner = CodeRunner(self.config)
        conv_memory = ConversationMemory()

        tools = {
            "file_tool": file_tool,
            "shell_tool": shell_tool,
            "code_runner": code_runner,
        }

        agent = AgentClass(
            name=task.agent,
            role=task.task,
            llm_router=self.llm_router,
            tools=tools,
            memory=conv_memory,
            config=self.config,
        )

        result = await agent.execute(task)
        return result
