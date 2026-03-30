"""AI Company Framework - CLI Interface

Provides a rich terminal UI for interacting with the AI Company Framework.
All commands use Rich for beautiful output.
"""

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree
from rich import print as rprint
from rich.prompt import Confirm

console = Console()
app = typer.Typer(
    name="aicompany",
    help="AI Company Framework - Build software with AI agents",
    rich_markup_mode="rich",
    no_args_is_help=True,
)

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    """Load configuration from config.yaml."""
    if not CONFIG_PATH.exists():
        console.print("[red]Error:[/red] config.yaml not found. Please create one from the template.")
        raise typer.Exit(1)
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


def print_banner():
    """Print the AI Company Framework banner."""
    banner = Text()
    banner.append("  AI Company Framework\n", style="bold cyan")
    banner.append("  Build entire projects with autonomous AI agents\n", style="dim")
    console.print(Panel(banner, border_style="cyan", padding=(0, 2)))


@app.command("start")
def start(
    description: str = typer.Argument(..., help="Project description - what do you want to build?"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="LLM provider override (gemini, openrouter, groq, nim, together)"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output directory name override"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show plan without executing"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """
    [bold green]Start[/bold green] the AI company pipeline to build your project.

    Example:
        aicompany start "Build a REST API for a todo app with user auth"
    """
    print_banner()

    config = load_config()

    if provider:
        if provider not in config.get("providers", {}):
            console.print(f"[red]Error:[/red] Unknown provider '{provider}'. Available: {', '.join(config.get('providers', {}).keys())}")
            raise typer.Exit(1)
        config["provider"] = provider
        console.print(f"[yellow]Using provider:[/yellow] {provider}")

    console.print(f"\n[bold]Project Description:[/bold] {description}\n")

    # Lazy imports to keep startup fast
    from orchestrator.ceo import CEOAgent
    from orchestrator.planner import Planner
    from orchestrator.executor import Executor
    from llm.router import LLMRouter
    from memory.project_memory import ProjectMemory
    from orchestrator.event_bus import EventBus

    async def run_pipeline():
        event_bus = EventBus()
        llm_router = LLMRouter(config)
        project_memory = ProjectMemory(config)

        # Step 1: CEO Analysis
        console.print("[bold cyan]Step 1/3:[/bold cyan] CEO analyzing project requirements...")
        ceo = CEOAgent(llm_router, config)

        try:
            project_plan = await ceo.create_project_plan(description)
        except Exception as e:
            console.print(f"[red]CEO analysis failed:[/red] {e}")
            raise typer.Exit(1)

        console.print(f"[green]Plan created:[/green] {len(project_plan.tasks)} tasks identified\n")

        # Display the plan
        plan_table = Table(title="Project Plan", show_header=True, header_style="bold magenta")
        plan_table.add_column("ID", style="dim", width=6)
        plan_table.add_column("Agent", style="cyan", width=12)
        plan_table.add_column("Task", style="white")
        plan_table.add_column("Priority", style="yellow", width=8)
        plan_table.add_column("Deps", style="dim", width=10)

        for task in project_plan.tasks:
            deps_str = ", ".join(task.dependencies) if task.dependencies else "-"
            plan_table.add_row(
                task.id,
                task.agent,
                task.task,
                str(task.priority),
                deps_str,
            )

        console.print(plan_table)
        console.print()

        if dry_run:
            console.print("[yellow]Dry run mode - stopping before execution.[/yellow]")
            return

        if not Confirm.ask("[bold]Execute this plan?[/bold]", default=True):
            console.print("[yellow]Aborted.[/yellow]")
            return

        # Step 2: Planner
        console.print("[bold cyan]Step 2/3:[/bold cyan] Planner building execution graph...")
        planner = Planner(config)
        execution_plan = planner.create_execution_plan(project_plan)
        console.print(f"[green]Execution graph ready:[/green] {len(execution_plan.ordered_batches)} execution batches\n")

        # Step 3: Executor
        console.print("[bold cyan]Step 3/3:[/bold cyan] Executor running agent pipeline...\n")
        executor = Executor(config, llm_router, project_memory, event_bus)

        try:
            results = await executor.execute(execution_plan, project_plan)
        except Exception as e:
            console.print(f"[red]Execution error:[/red] {e}")
            if verbose:
                import traceback
                traceback.print_exc()
            raise typer.Exit(1)

        # Final summary
        console.print("\n")
        success_count = sum(1 for r in results if r.get("success"))
        fail_count = len(results) - success_count

        summary_table = Table(title="Execution Summary", show_header=True, header_style="bold")
        summary_table.add_column("Task ID", style="dim")
        summary_table.add_column("Agent", style="cyan")
        summary_table.add_column("Status")
        summary_table.add_column("Files Created", style="green")

        for r in results:
            status = "[green]SUCCESS[/green]" if r.get("success") else "[red]FAILED[/red]"
            files = str(len(r.get("files_created", [])))
            summary_table.add_row(r.get("task_id", "?"), r.get("agent", "?"), status, files)

        console.print(summary_table)

        workspace = Path(config.get("workspace_dir", "workspace"))
        console.print(f"\n[bold green]Project complete![/bold green] Files saved to: [cyan]{workspace}[/cyan]")
        console.print(f"  Tasks succeeded: [green]{success_count}[/green]")
        console.print(f"  Tasks failed:    [red]{fail_count}[/red]\n")

        project_memory.save_to_disk()

    asyncio.run(run_pipeline())


@app.command("status")
def status():
    """Show the [bold]current project status[/bold] from workspace memory."""
    print_banner()
    config = load_config()

    from memory.project_memory import ProjectMemory
    memory = ProjectMemory(config)
    memory.load_from_disk()

    summary = memory.get_summary()
    if not summary:
        console.print("[yellow]No active project found.[/yellow] Run [bold]aicompany start[/bold] to begin.")
        return

    console.print(Panel(summary, title="Project Status", border_style="green"))

    structure = memory.get_project_structure()
    if structure.get("files"):
        tree = Tree("[bold]Workspace Files[/bold]")
        by_agent: dict = {}
        for f in structure["files"]:
            agent = f.get("agent", "unknown")
            if agent not in by_agent:
                by_agent[agent] = []
            by_agent[agent].append(f)

        for agent, files in by_agent.items():
            branch = tree.add(f"[cyan]{agent}[/cyan]")
            for f in files:
                branch.add(f"[dim]{f['path']}[/dim]  {f.get('description', '')}")

        console.print(tree)


@app.command("agents")
def agents():
    """List all [bold]available agents[/bold] and their specializations."""
    print_banner()

    agent_data = [
        ("CEO", "orchestrator/ceo.py", "Analyzes requirements and creates project plans", "Planning, task decomposition, prioritization"),
        ("UI Agent", "agents/ui_agent.py", "Builds React/Vue/Angular frontends", "React, TypeScript, Tailwind CSS, components"),
        ("Backend Agent", "agents/backend_agent.py", "Builds FastAPI/Django backends", "FastAPI, SQLAlchemy, Pydantic, REST APIs"),
        ("DevOps Agent", "agents/devops_agent.py", "Handles deployment infrastructure", "Docker, CI/CD, GitHub Actions, Nginx"),
        ("QA Agent", "agents/qa_agent.py", "Creates and runs tests", "pytest, Jest, integration tests, coverage"),
        ("Docs Agent", "agents/docs_agent.py", "Writes documentation", "README, API docs, architecture diagrams"),
        ("Security Agent", "agents/security_agent.py", "Security review and hardening", "OWASP, secrets, auth, .env configs"),
    ]

    table = Table(title="Available Agents", show_header=True, header_style="bold magenta", show_lines=True)
    table.add_column("Agent", style="bold cyan", width=16)
    table.add_column("Module", style="dim", width=28)
    table.add_column("Role", style="white")
    table.add_column("Specialization", style="yellow")

    for name, module, role, spec in agent_data:
        table.add_row(name, module, role, spec)

    console.print(table)


@app.command("config")
def config_cmd():
    """Show [bold]current configuration[/bold]."""
    print_banner()
    config = load_config()

    # Mask API keys
    def mask_keys(obj, depth=0):
        if isinstance(obj, dict):
            result = {}
            for k, v in obj.items():
                if "api_key" in k.lower() or "secret" in k.lower():
                    result[k] = "****" + str(v)[-4:] if len(str(v)) > 4 else "****"
                else:
                    result[k] = mask_keys(v, depth + 1)
            return result
        return obj

    safe_config = mask_keys(config)

    console.print(Panel(
        yaml.dump(safe_config, default_flow_style=False),
        title="Current Configuration",
        border_style="blue",
    ))

    console.print(f"[dim]Config file:[/dim] {CONFIG_PATH.resolve()}")


@app.command("workspace")
def workspace_cmd(
    path: Optional[str] = typer.Argument(None, help="Sub-path within workspace to list"),
):
    """List [bold]workspace files[/bold] and directory structure."""
    print_banner()
    config = load_config()

    workspace_dir = Path(config.get("workspace_dir", "workspace"))
    if path:
        workspace_dir = workspace_dir / path

    if not workspace_dir.exists():
        console.print(f"[yellow]Workspace directory not found:[/yellow] {workspace_dir}")
        console.print("Run [bold]aicompany start[/bold] to generate files.")
        return

    def build_tree(directory: Path, tree_node, max_depth=4, current_depth=0):
        if current_depth >= max_depth:
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return
        for entry in entries:
            if entry.name.startswith(".") or entry.name == "__pycache__":
                continue
            if entry.is_dir():
                branch = tree_node.add(f"[bold blue]{entry.name}/[/bold blue]")
                build_tree(entry, branch, max_depth, current_depth + 1)
            else:
                size = entry.stat().st_size
                size_str = f"[dim]{size:,} bytes[/dim]" if size < 1024 else f"[dim]{size // 1024} KB[/dim]"
                tree_node.add(f"[green]{entry.name}[/green]  {size_str}")

    tree = Tree(f"[bold]{workspace_dir.resolve()}[/bold]")
    build_tree(workspace_dir, tree)
    console.print(tree)


@app.command("logs")
def logs(
    task_id: Optional[str] = typer.Argument(None, help="Filter logs by task ID"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of log lines to show"),
):
    """Show [bold]execution logs[/bold] from the last run."""
    print_banner()
    config = load_config()

    log_path = Path(config.get("workspace_dir", "workspace")) / ".logs" / "execution.log"

    if not log_path.exists():
        console.print("[yellow]No logs found.[/yellow] Run a project first.")
        return

    with open(log_path, "r") as f:
        all_lines = f.readlines()

    if task_id:
        all_lines = [l for l in all_lines if task_id in l]

    display_lines = all_lines[-lines:]

    console.print(Panel(
        "".join(display_lines) or "[dim]No matching log entries.[/dim]",
        title=f"Execution Logs (last {lines} lines)",
        border_style="dim",
    ))


if __name__ == "__main__":
    app()
