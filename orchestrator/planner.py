"""Planner - Converts a CEO ProjectPlan into an ordered execution graph.

The Planner resolves task dependencies, detects cycles, and groups tasks
into execution batches so that independent tasks can run in parallel.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set

from rich.console import Console

from orchestrator.ceo import ProjectPlan, Task
from orchestrator.workflow_graph import WorkflowGraph, TaskNode

console = Console()


@dataclass
class ExecutionBatch:
    """A group of tasks that can be executed in parallel."""

    batch_number: int
    tasks: List[Task] = field(default_factory=list)

    def __repr__(self) -> str:
        task_ids = [t.id for t in self.tasks]
        return f"Batch {self.batch_number}: {task_ids}"


@dataclass
class ExecutionPlan:
    """Complete ordered execution plan produced by the Planner.

    Attributes:
        project_plan: Original project plan from CEO.
        ordered_batches: List of batches to execute in order.
        workflow_graph: Underlying DAG for visualization.
    """

    project_plan: ProjectPlan
    ordered_batches: List[ExecutionBatch] = field(default_factory=list)
    workflow_graph: WorkflowGraph = field(default_factory=lambda: WorkflowGraph())

    @property
    def total_tasks(self) -> int:
        return sum(len(b.tasks) for b in self.ordered_batches)

    @property
    def all_tasks(self) -> List[Task]:
        return [t for b in self.ordered_batches for t in b.tasks]


class Planner:
    """Builds an optimized execution plan from a CEO project plan.

    The Planner uses topological sorting on a directed acyclic graph (DAG)
    to determine the safe execution order, then groups independent tasks
    into parallel batches.
    """

    def __init__(self, config: dict):
        """Initialize the Planner.

        Args:
            config: Application configuration dict.
        """
        self.config = config
        self.parallel_agents = config.get("parallel_agents", True)

    def create_execution_plan(self, project_plan: ProjectPlan) -> ExecutionPlan:
        """Convert a ProjectPlan into an ordered ExecutionPlan.

        Args:
            project_plan: The plan produced by the CEO agent.

        Returns:
            ExecutionPlan with dependency-resolved ordered batches.

        Raises:
            ValueError: If the task graph contains a cycle.
        """
        graph = WorkflowGraph()
        task_map: Dict[str, Task] = {}

        # Register all tasks as nodes
        for task in project_plan.tasks:
            task_map[task.id] = task
            node = TaskNode(
                task_id=task.id,
                agent=task.agent,
                task_name=task.task,
                description=task.description,
                priority=task.priority,
            )
            graph.add_task(node)

        # Register dependencies
        for task in project_plan.tasks:
            for dep_id in task.dependencies:
                if dep_id in task_map:
                    try:
                        graph.add_dependency(dep_id, task.id)
                    except ValueError as e:
                        console.print(f"[yellow]Warning:[/yellow] Skipping bad dependency {dep_id}->{task.id}: {e}")
                else:
                    console.print(f"[yellow]Warning:[/yellow] Task {task.id} references unknown dependency {dep_id}, ignoring.")

        # Get parallel batches
        try:
            if self.parallel_agents:
                raw_batches = graph.get_parallel_batches()
            else:
                # Sequential: each task is its own batch
                raw_batches = [[tid] for tid in graph.get_execution_order()]
        except ValueError as e:
            console.print(f"[red]Planner error:[/red] {e}")
            console.print("[yellow]Falling back to sequential execution based on priority.[/yellow]")
            sorted_tasks = sorted(project_plan.tasks, key=lambda t: t.priority)
            raw_batches = [[t.id] for t in sorted_tasks]

        execution_batches = []
        for i, batch_ids in enumerate(raw_batches, start=1):
            tasks_in_batch = []
            for tid in batch_ids:
                if tid in task_map:
                    tasks_in_batch.append(task_map[tid])
            if tasks_in_batch:
                # Sort within batch by priority
                tasks_in_batch.sort(key=lambda t: t.priority)
                execution_batches.append(ExecutionBatch(batch_number=i, tasks=tasks_in_batch))

        plan = ExecutionPlan(
            project_plan=project_plan,
            ordered_batches=execution_batches,
            workflow_graph=graph,
        )

        console.print(f"[dim]Planner: {len(execution_batches)} batches, {plan.total_tasks} tasks total.[/dim]")
        return plan

    def _validate_dependencies(self, tasks: List[Task]) -> List[str]:
        """Check for missing dependency references.

        Args:
            tasks: List of all tasks.

        Returns:
            List of warning messages.
        """
        warnings = []
        task_ids: Set[str] = {t.id for t in tasks}
        for task in tasks:
            for dep in task.dependencies:
                if dep not in task_ids:
                    warnings.append(f"Task {task.id} references missing dependency '{dep}'")
        return warnings
