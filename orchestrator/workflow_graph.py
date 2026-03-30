"""Workflow Graph - NetworkX-based DAG for task dependency management.

Provides a directed acyclic graph abstraction for scheduling tasks,
detecting cycles, computing topological order, and grouping tasks
into parallel execution batches.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set

try:
    import networkx as nx
    _HAS_NETWORKX = True
except ImportError:
    _HAS_NETWORKX = False

from rich.console import Console

console = Console()


@dataclass
class TaskNode:
    """Represents a task node in the workflow graph.

    Attributes:
        task_id: Unique identifier, e.g. 'T001'.
        agent: Agent type responsible for this task.
        task_name: Short human-readable task name.
        description: Detailed task description.
        priority: Execution priority (1 = highest).
        status: Current execution status.
    """

    task_id: str
    agent: str
    task_name: str
    description: str
    priority: int = 5
    status: str = "pending"

    def __hash__(self):
        return hash(self.task_id)

    def __eq__(self, other):
        if isinstance(other, TaskNode):
            return self.task_id == other.task_id
        return False


class WorkflowGraph:
    """Directed Acyclic Graph for workflow task scheduling.

    Uses NetworkX when available, falling back to a pure-Python
    implementation for environments without it.
    """

    def __init__(self):
        """Initialize an empty workflow graph."""
        self._nodes: Dict[str, TaskNode] = {}
        self._edges: Dict[str, Set[str]] = {}  # upstream_id -> set of downstream_ids
        self._reverse_edges: Dict[str, Set[str]] = {}  # downstream_id -> set of upstream_ids

        if _HAS_NETWORKX:
            self._graph = nx.DiGraph()
        else:
            self._graph = None
            console.print("[yellow]Warning:[/yellow] networkx not installed, using fallback DAG.")

    def add_task(self, node: TaskNode) -> None:
        """Add a task node to the graph.

        Args:
            node: TaskNode to add.
        """
        self._nodes[node.task_id] = node
        if node.task_id not in self._edges:
            self._edges[node.task_id] = set()
        if node.task_id not in self._reverse_edges:
            self._reverse_edges[node.task_id] = set()

        if self._graph is not None:
            self._graph.add_node(
                node.task_id,
                agent=node.agent,
                task_name=node.task_name,
                priority=node.priority,
            )

    def add_dependency(self, upstream_id: str, downstream_id: str) -> None:
        """Add a dependency edge: upstream must complete before downstream.

        Args:
            upstream_id: Task that must run first.
            downstream_id: Task that depends on upstream.

        Raises:
            ValueError: If adding this edge would create a cycle.
        """
        if upstream_id == downstream_id:
            raise ValueError(f"Task {upstream_id} cannot depend on itself.")

        if upstream_id not in self._nodes:
            raise ValueError(f"Unknown upstream task: {upstream_id}")
        if downstream_id not in self._nodes:
            raise ValueError(f"Unknown downstream task: {downstream_id}")

        # Cycle detection before adding
        if self._would_create_cycle(upstream_id, downstream_id):
            raise ValueError(
                f"Adding edge {upstream_id} -> {downstream_id} would create a cycle."
            )

        self._edges[upstream_id].add(downstream_id)
        self._reverse_edges[downstream_id].add(upstream_id)

        if self._graph is not None:
            self._graph.add_edge(upstream_id, downstream_id)

    def _would_create_cycle(self, upstream_id: str, downstream_id: str) -> bool:
        """Check if adding an edge would create a cycle using DFS from downstream.

        Args:
            upstream_id: Proposed edge source.
            downstream_id: Proposed edge destination.

        Returns:
            True if a cycle would be created.
        """
        # If downstream can reach upstream, adding upstream->downstream creates cycle
        visited: Set[str] = set()
        stack = [downstream_id]
        while stack:
            current = stack.pop()
            if current == upstream_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            for dep in self._edges.get(current, set()):
                stack.append(dep)
        return False

    def get_execution_order(self) -> List[str]:
        """Return a topologically sorted list of task IDs.

        Returns:
            Ordered list of task IDs safe for sequential execution.

        Raises:
            ValueError: If graph contains a cycle.
        """
        if self._graph is not None and _HAS_NETWORKX:
            try:
                return list(nx.topological_sort(self._graph))
            except nx.NetworkXUnfeasible:
                raise ValueError("Workflow graph contains a cycle - cannot determine execution order.")

        return self._topo_sort_fallback()

    def _topo_sort_fallback(self) -> List[str]:
        """Kahn's algorithm for topological sort without networkx.

        Returns:
            Topologically sorted list of task IDs.

        Raises:
            ValueError: If cycle detected.
        """
        in_degree: Dict[str, int] = {tid: 0 for tid in self._nodes}
        for tid in self._nodes:
            for downstream in self._edges.get(tid, set()):
                in_degree[downstream] = in_degree.get(downstream, 0) + 1

        queue = [tid for tid, deg in in_degree.items() if deg == 0]
        queue.sort(key=lambda tid: self._nodes[tid].priority)
        result = []

        while queue:
            current = queue.pop(0)
            result.append(current)
            for downstream in sorted(self._edges.get(current, set())):
                in_degree[downstream] -= 1
                if in_degree[downstream] == 0:
                    queue.append(downstream)
                    queue.sort(key=lambda tid: self._nodes[tid].priority)

        if len(result) != len(self._nodes):
            raise ValueError("Cycle detected in workflow graph.")

        return result

    def get_parallel_batches(self) -> List[List[str]]:
        """Group tasks into parallel execution batches.

        Tasks in the same batch have no dependencies on each other
        and all their predecessors are in earlier batches.

        Returns:
            List of batches, each batch is a list of task IDs.

        Raises:
            ValueError: If graph contains a cycle.
        """
        if self._graph is not None and _HAS_NETWORKX:
            try:
                return list(nx.topological_generations(self._graph))
            except nx.NetworkXUnfeasible:
                raise ValueError("Cannot compute parallel batches: graph contains a cycle.")

        return self._parallel_batches_fallback()

    def _parallel_batches_fallback(self) -> List[List[str]]:
        """Compute parallel batches without networkx.

        Returns:
            List of parallel execution batches.
        """
        remaining: Set[str] = set(self._nodes.keys())
        completed: Set[str] = set()
        batches: List[List[str]] = []

        while remaining:
            # Tasks whose all prerequisites are completed
            ready = [
                tid for tid in remaining
                if self._reverse_edges.get(tid, set()).issubset(completed)
            ]
            if not ready:
                # Shouldn't happen if graph is acyclic
                raise ValueError("Cycle detected: no tasks are ready to execute.")

            ready.sort(key=lambda tid: self._nodes[tid].priority)
            batches.append(ready)
            for tid in ready:
                remaining.remove(tid)
                completed.add(tid)

        return batches

    def get_node(self, task_id: str) -> Optional[TaskNode]:
        """Retrieve a TaskNode by ID.

        Args:
            task_id: Task identifier.

        Returns:
            TaskNode or None if not found.
        """
        return self._nodes.get(task_id)

    def update_status(self, task_id: str, status: str) -> None:
        """Update the status of a task node.

        Args:
            task_id: Task to update.
            status: New status string (pending, running, done, failed).
        """
        if task_id in self._nodes:
            self._nodes[task_id].status = status

    def visualize(self) -> str:
        """Render an ASCII art representation of the workflow graph.

        Returns:
            Multi-line string with ASCII art DAG visualization.
        """
        lines = ["Workflow Graph:", "=" * 40]

        try:
            execution_order = self.get_execution_order()
        except ValueError:
            return "Cannot visualize: graph contains a cycle."

        for tid in execution_order:
            node = self._nodes[tid]
            deps = sorted(self._reverse_edges.get(tid, set()))
            dep_str = f" <- [{', '.join(deps)}]" if deps else ""
            status_icon = {
                "pending": "○",
                "running": "◉",
                "done": "●",
                "failed": "✗",
            }.get(node.status, "?")
            lines.append(
                f"  {status_icon} [{tid}] {node.agent}: {node.task_name[:40]}{dep_str}"
            )

        lines.append("=" * 40)
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._nodes)

    def __repr__(self) -> str:
        return f"WorkflowGraph(nodes={len(self._nodes)}, edges={sum(len(v) for v in self._edges.values())})"
