# 🏢 AI Company Framework

> A CLI-based multi-agent AI development system that behaves like an AI software company.

Type a project description in your terminal, and an army of specialized AI agents will design, build, test, document, and containerize it — automatically.

```
ai-company start "Build a SaaS dashboard with React and FastAPI"
```

---

## 🏗️ Architecture

```
User → CLI → CEO Agent → Planner → Task Graph → Executor → Agents → Tools → Workspace
```

```
ai-company/
│
├── main.py                    Entry point
├── cli.py                     Typer CLI (start, status, agents, config, workspace, logs)
├── config.yaml                Provider & security configuration
├── requirements.txt           Python dependencies
├── setup.py / pyproject.toml  Package installation
├── install.sh                 One-command bootstrap script
│
├── orchestrator/
│   ├── ceo.py                 CEO agent - analyzes requests, creates project plan
│   ├── planner.py             Converts plan to dependency-resolved execution batches
│   ├── executor.py            Async parallel task runner with retries
│   ├── workflow_graph.py      NetworkX DAG for dependency management
│   └── event_bus.py           Pub/sub event system
│
├── agents/
│   ├── base_agent.py          Abstract base class for all agents
│   ├── backend_agent.py       FastAPI / SQLAlchemy / Pydantic specialist
│   ├── ui_agent.py            React / TypeScript / Tailwind specialist
│   ├── devops_agent.py        Docker / CI-CD / Nginx specialist
│   ├── qa_agent.py            pytest / Jest test specialist
│   ├── docs_agent.py          README / API docs specialist
│   └── security_agent.py     OWASP / secrets hardening specialist
│
├── llm/
│   ├── router.py              Unified async LLM interface
│   ├── gemini_provider.py     Google Gemini provider
│   ├── openrouter_provider.py OpenRouter provider
│   └── nim_provider.py        NIM + Groq + Together AI providers
│
├── tools/
│   ├── file_tool.py           Sandboxed file I/O (read, write, edit, list)
│   ├── shell_tool.py          Whitelisted command execution
│   ├── git_tool.py            GitPython wrapper
│   ├── code_runner.py         Python & pytest runner
│   └── dependency_manager.py pip / npm installer
│
├── memory/
│   ├── project_memory.py      Persistent JSON project state
│   ├── vector_memory.py       FAISS + sentence-transformers semantic search
│   └── conversation_memory.py Per-agent rolling conversation history
│
├── plugins/
│   ├── __init__.py            Plugin system documentation
│   └── blockchain_agent.py   Example: Solidity / Web3 agent plugin
│
└── workspace/                 Generated project files land here
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-org/ai-company-framework
cd ai-company-framework
bash install.sh
source .venv/bin/activate
```

### 2. Configure your LLM provider

Edit `config.yaml`:

```yaml
provider: openrouter          # or: gemini | nim | groq | together
model: deepseek/deepseek-chat
api_key: YOUR_API_KEY
```

Or use environment variables — copy `.env.example` to `.env` and fill in your keys.

### 3. Build something

```bash
# Build a full-stack SaaS app
ai-company start "Build a SaaS dashboard with React frontend and FastAPI backend, including user authentication, subscription tiers, and a metrics dashboard"

# Preview plan without running
ai-company start "Build a REST API for a todo app" --dry-run

# Use a specific provider
ai-company start "Build a FastAPI microservice" --provider groq

# Check what was built
ai-company status
ai-company workspace
```

---

## 🤖 Agent System

Each agent receives a task, reasons about it using an LLM, generates complete code, and saves files to the workspace.

| Agent | Specialization | Output |
|-------|---------------|--------|
| **CEO** | Project analysis & task decomposition | Project plan JSON |
| **Backend** | FastAPI, SQLAlchemy, Pydantic, JWT | `backend/` directory |
| **UI** | React 18, TypeScript, Tailwind CSS | `frontend/` directory |
| **DevOps** | Docker, GitHub Actions, Nginx | `Dockerfile`, `docker-compose.yml`, `.github/` |
| **QA** | pytest, Jest, integration tests | `tests/` directory |
| **Docs** | README, API docs, architecture | `*.md` files |
| **Security** | OWASP, secrets, auth hardening | `.env.example`, security configs |

```bash
# List all agents
ai-company agents
```

---

## 🔌 LLM Providers

| Provider | Config Key | Notes |
|----------|-----------|-------|
| **OpenRouter** | `openrouter` | Access 200+ models (DeepSeek, Claude, GPT-4, Llama, etc.) |
| **Google Gemini** | `gemini` | Gemini Pro / Flash via Google AI Studio |
| **NVIDIA NIM** | `nim` | NVIDIA-optimized Llama, Mistral, etc. |
| **Groq** | `groq` | Ultra-fast Llama 3, Mixtral inference |
| **Together AI** | `together` | Wide selection of open-source models |

Switch providers at runtime:
```bash
ai-company start "Build an API" --provider groq
```

Switch in config.yaml:
```yaml
provider: gemini
providers:
  gemini:
    model: gemini-1.5-pro
    api_key: YOUR_GEMINI_KEY
```

---

## ⚙️ Configuration

```yaml
# config.yaml
provider: openrouter          # Active provider
model: deepseek/deepseek-chat # Default model
api_key: YOUR_API_KEY         # Top-level fallback key

workspace_dir: workspace      # Where generated files go
max_retries: 3                # Per-task retry attempts
parallel_agents: true         # Run independent tasks concurrently
log_level: INFO

providers:
  openrouter:
    model: deepseek/deepseek-chat
    api_key: YOUR_KEY
    base_url: https://openrouter.ai/api/v1
  groq:
    model: llama3-70b-8192
    api_key: YOUR_KEY
    base_url: https://api.groq.com/openai/v1

security:
  allowed_commands:
    - pip
    - npm
    - pytest
    - docker
    - git
    - python
    - node
    - npx
    - yarn
  max_command_timeout: 120
```

---

## 🔒 Security

- **Command whitelist**: The shell tool only executes commands whose binary is in the whitelist.
- **Workspace sandboxing**: The file tool rejects any path that resolves outside the workspace directory (path traversal protection).
- **API key masking**: The `ai-company config` command masks all API keys in output.

---

## 🔌 Plugin System

Add a custom agent by creating a file in the `plugins/` directory:

```python
# plugins/ml_agent.py
from agents.base_agent import BaseAgent, AgentResult

class MLAgent(BaseAgent):
    def _build_system_prompt(self) -> str:
        return "You are an expert ML engineer specializing in PyTorch and scikit-learn..."

    async def execute(self, task) -> AgentResult:
        prompt = f"Build ML code for: {task.task}\n{task.description}\n{self._build_file_response_format()}"
        raw = await self._call_llm(prompt, max_tokens=8192)
        files = self._parse_files_response(raw)
        created = self._write_files_from_response(files, task)
        return AgentResult(success=True, files_created=created, output=f"ML task done: {len(created)} files")
```

See `plugins/blockchain_agent.py` for a complete example.

---

## 📊 CLI Commands

```bash
ai-company start "your project description"
ai-company start "Build an app" --provider groq --output my-project
ai-company start "Build an app" --dry-run
ai-company status
ai-company workspace
ai-company agents
ai-company config
ai-company logs
```

---

## 🔄 Autonomous Development Loop

```
1. CEO creates project plan
2. Planner builds dependency DAG
3. Executor runs agents in parallel batches
4. Failed tasks retry with exponential backoff
5. Results saved to project memory
6. Summary displayed in terminal
```

---

## 📋 Requirements

- Python 3.10+
- One LLM provider API key (OpenRouter, Gemini, Groq, NIM, or Together)

---

## 📄 License

MIT
