"""Plugins package - dynamically loaded custom agents.

Place custom agent files in this directory. Each plugin must define a class
that inherits from agents.base_agent.BaseAgent.

Plugin naming convention:
  - File: plugins/my_agent.py
  - Class: MyAgent

The executor will automatically discover plugins registered in config.yaml.

Example plugin structure:
    from agents.base_agent import BaseAgent, AgentResult

    class BlockchainAgent(BaseAgent):
        def _build_system_prompt(self) -> str:
            return "You are a blockchain development expert..."

        async def execute(self, task) -> AgentResult:
            ...
"""
