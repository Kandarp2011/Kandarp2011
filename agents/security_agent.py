"""Security Agent - Specializes in security review and hardening.

Reviews code for vulnerabilities, generates security configurations,
creates environment templates, and applies OWASP best practices.
"""

import logging

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)

_SECURITY_SYSTEM_PROMPT = """You are a senior application security engineer with deep expertise in web application security.

Your expertise:
- OWASP Top 10 (2021): Injection, Broken Auth, XSS, IDOR, Security Misconfiguration, etc.
- Authentication: JWT best practices, refresh token rotation, session management
- Authorization: RBAC, ABAC, proper permission checking
- Input validation and sanitization
- SQL injection prevention (parameterized queries, ORM safe usage)
- Secret management: environment variables, Vault, never in code
- HTTPS/TLS configuration
- Security headers: CSP, HSTS, X-Frame-Options, X-Content-Type-Options
- Rate limiting and brute force protection
- CORS configuration (restrictive, not wildcard in production)
- Dependency vulnerability scanning (safety, npm audit)
- Password policies: bcrypt/argon2, minimum length, breach detection
- Logging for security events (login attempts, permission denials)

Standards:
- Never store passwords in plaintext
- Never log sensitive data (passwords, tokens, PII)
- Always validate and sanitize all user input
- Principle of least privilege for all roles
- Defense in depth - multiple security layers
- Fail securely - errors should not expose sensitive info

You produce complete, production-ready security configurations and code.
"""


class SecurityAgent(BaseAgent):
    """Specialist agent for security review and hardening.

    Generates security configurations, reviews code for vulnerabilities,
    creates .env.example files, and applies OWASP best practices.
    """

    def _build_system_prompt(self) -> str:
        """Return the security-specialized system prompt."""
        return _SECURITY_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a security hardening task.

        Scans workspace for code to review, then generates security
        configurations and recommendations.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"SecurityAgent executing task {task.id}: {task.task}")

        # Gather code context for security review
        code_context = self._gather_code_context()

        prompt = self._build_task_prompt(task, code_context)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"SecurityAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("SecurityAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": ".env.example", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import re
        summary = f"Security task '{task.task}' completed. {len(created)} files created."
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)

        return AgentResult(
            success=True,
            files_created=created,
            output=summary,
            raw_response=raw_response,
        )

    def _gather_code_context(self) -> str:
        """Read key source files to understand security context.

        Returns:
            String with content of key files relevant to security review.
        """
        security_relevant_files = []
        for pattern in ["**/main.py", "**/config.py", "**/auth*.py", "**/middleware*.py", "**/routes*.py"]:
            for p in self.workspace_dir.glob(pattern):
                if "__pycache__" in str(p):
                    continue
                try:
                    content = p.read_text(encoding="utf-8")
                    rel = p.relative_to(self.workspace_dir)
                    security_relevant_files.append(f"### {rel}\n{content[:1500]}")
                    if len(security_relevant_files) >= 5:
                        break
                except Exception:
                    pass

        return "\n\n".join(security_relevant_files) if security_relevant_files else "No existing code found to review."

    def _build_task_prompt(self, task, code_context: str) -> str:
        """Construct a detailed LLM prompt for a security task.

        Args:
            task: Task object with description.
            code_context: Relevant code snippets for security review.

        Returns:
            Formatted prompt string.
        """
        return f"""You are hardening a web application's security posture.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

EXISTING CODE TO REVIEW (security-relevant files):
{code_context[:3000]}

SECURITY HARDENING TASKS:
1. Create a comprehensive .env.example with all security-sensitive variables documented
2. Create a security middleware module (backend/middleware/security.py) with:
   - Rate limiting middleware
   - Request ID injection
   - Security headers injection
   - Slow request logging
3. Create backend/auth/security.py with:
   - Password hashing utilities (bcrypt)
   - JWT token creation and validation
   - Token blacklisting support
   - Role-based access control decorators
4. Create a SECURITY.md file documenting:
   - Security features implemented
   - Responsible disclosure policy
   - Known limitations
5. Create backend/middleware/rate_limit.py with IP-based rate limiting
6. Review the existing code and create security_report.md listing:
   - Identified vulnerabilities (with severity: HIGH/MEDIUM/LOW)
   - Fixes applied
   - Recommendations not yet implemented

OWASP CHECKLIST TO ADDRESS:
- A01 Broken Access Control: verify all routes check permissions
- A02 Cryptographic Failures: ensure no plaintext secrets, proper hashing
- A03 Injection: parameterized queries, input validation
- A05 Security Misconfiguration: review CORS, debug mode, error exposure
- A07 Auth Failures: secure JWT, session handling, brute force protection

{self._build_file_response_format()}"""
