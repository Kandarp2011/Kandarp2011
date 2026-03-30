"""DevOps Agent - Specializes in containerization, CI/CD, and deployment.

Generates Dockerfiles, docker-compose configurations, GitHub Actions
workflows, Nginx configs, and Kubernetes manifests.
"""

import logging

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_DEVOPS_SYSTEM_PROMPT = """You are an elite DevOps engineer specializing in containerization and CI/CD.

Your expertise:
- Docker: multi-stage builds, layer caching optimization, security best practices
- docker-compose v3.8+ for local development and staging
- GitHub Actions: comprehensive CI/CD workflows with caching, matrix builds, secrets
- Nginx: reverse proxy configuration, SSL/TLS, rate limiting, gzip compression
- Kubernetes: Deployments, Services, Ingress, ConfigMaps, Secrets, HPA
- Terraform / infrastructure as code concepts
- Cloud deployments: AWS ECS, GCP Cloud Run, Azure Container Apps
- Security: non-root containers, read-only filesystems, secret management
- Health checks and graceful shutdown handling
- Log aggregation and monitoring setup (Prometheus, Grafana basics)

Standards:
- Always use specific image versions (never :latest in production)
- Multi-stage Dockerfiles to minimize final image size
- .dockerignore to exclude unnecessary files
- Environment variable injection via secrets, not hardcoded values
- GitHub Actions with proper caching (pip, npm, docker layers)
- Nginx with security headers (HSTS, CSP, X-Frame-Options, etc.)
- docker-compose with health checks and restart policies
- Always include a Makefile with common commands

You produce complete, production-hardened infrastructure code.
"""


class DevOpsAgent(BaseAgent):
    """Specialist agent for DevOps, containerization, and CI/CD.

    Generates Docker, docker-compose, GitHub Actions, Nginx,
    and related infrastructure configuration files.
    """

    def _build_system_prompt(self) -> str:
        """Return the DevOps-specialized system prompt."""
        return _DEVOPS_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a DevOps infrastructure task.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"DevOpsAgent executing task {task.id}: {task.task}")

        prompt = self._build_task_prompt(task)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"DevOpsAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("DevOpsAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "docker-compose.yml", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import re
        summary = f"DevOps task '{task.task}' completed. {len(created)} files created."
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)

        return AgentResult(
            success=True,
            files_created=created,
            output=summary,
            raw_response=raw_response,
        )

    def _build_task_prompt(self, task) -> str:
        """Construct a detailed LLM prompt for a DevOps task.

        Args:
            task: Task object with description.

        Returns:
            Formatted prompt string.
        """
        return f"""You are setting up production-grade DevOps infrastructure.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

INFRASTRUCTURE REQUIREMENTS:
- Dockerfile for the backend (multi-stage build: builder + runtime stage)
- Dockerfile for the frontend if applicable (multi-stage: node builder + nginx server)
- docker-compose.yml for local development (includes db, redis if needed)
- docker-compose.prod.yml for production deployment
- .dockerignore files for each service
- GitHub Actions workflow (.github/workflows/ci.yml) that:
  * Runs on push to main and pull_request
  * Runs linting and tests
  * Builds and pushes Docker image to GitHub Container Registry (ghcr.io)
  * Uses caching for pip/npm and Docker layers
  * Has separate jobs for test, build, deploy
- Nginx configuration (nginx/nginx.conf) for reverse proxying
- Makefile with targets: build, up, down, test, logs, shell
- .github/workflows/deploy.yml for deployment to production

SECURITY REQUIREMENTS:
- Non-root user in Dockerfiles (USER appuser)
- Read-only filesystem where possible
- No secrets in Dockerfiles or docker-compose (use .env)
- Nginx security headers (HSTS, X-Frame-Options, X-Content-Type-Options, CSP)
- Resource limits in docker-compose

{self._build_file_response_format()}"""
