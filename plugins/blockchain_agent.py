"""Blockchain Agent Plugin - Example custom agent for the plugin system.

Demonstrates how to create a custom agent plugin that the AI Company
Framework can dynamically load and use in project pipelines.

To use this plugin, add 'blockchain_agent' as an agent in a task returned
by the CEO, or reference it directly in a custom workflow.
"""

import logging

from agents.base_agent import BaseAgent, AgentResult

logger = logging.getLogger(__name__)


_BLOCKCHAIN_SYSTEM_PROMPT = """You are an expert blockchain and Web3 developer.

Your expertise includes:
- Solidity smart contract development (ERC-20, ERC-721, ERC-1155 standards)
- Hardhat and Foundry development frameworks
- OpenZeppelin contracts for security and standards compliance
- ethers.js / web3.js for frontend blockchain integration
- IPFS for decentralized storage
- DeFi protocol architecture (AMMs, lending protocols, yield aggregators)
- Gas optimization techniques for Solidity
- Smart contract security and audit readiness
- Deployment scripts for mainnet/testnet (Ethereum, Polygon, Arbitrum, Base)
- The Graph for blockchain data indexing

Code standards:
- All Solidity uses ^0.8.20 with SPDX-License-Identifier comments
- Include comprehensive NatSpec documentation
- Write Foundry tests with forge-std
- Always include a deployment script
- Use OpenZeppelin where applicable for security
- Never use tx.origin for auth - always msg.sender
- Include events for all state changes
- Follow checks-effects-interactions pattern

You produce complete, deployable smart contracts - never use placeholder comments.
"""


class BlockchainAgent(BaseAgent):
    """Plugin agent specializing in blockchain and Web3 development.

    Generates Solidity smart contracts, deployment scripts, tests,
    and frontend Web3 integration code.

    This is a demonstration plugin showing how to extend the AI Company
    Framework with custom agents.
    """

    def _build_system_prompt(self) -> str:
        """Return the blockchain-specialized system prompt."""
        return _BLOCKCHAIN_SYSTEM_PROMPT

    async def execute(self, task) -> AgentResult:
        """Execute a blockchain development task.

        Calls the LLM with a blockchain-focused prompt and writes all
        generated Solidity, test, and config files to the workspace.

        Args:
            task: Task object with .id, .task, .description fields.

        Returns:
            AgentResult with success status and list of created files.
        """
        logger.info(f"BlockchainAgent executing task {task.id}: {task.task}")

        prompt = self._build_task_prompt(task)

        try:
            raw_response = await self._call_llm(prompt, max_tokens=8192)
        except Exception as e:
            logger.error(f"BlockchainAgent LLM call failed: {e}")
            return AgentResult(
                success=False,
                errors=[f"LLM call failed: {e}"],
                raw_response="",
            )

        files = self._parse_files_response(raw_response)

        if not files:
            logger.warning("BlockchainAgent: No structured files found, attempting salvage.")
            if raw_response.strip():
                files = [{"filename": "contracts/Contract.sol", "content": raw_response}]
            else:
                return AgentResult(
                    success=False,
                    errors=["LLM returned empty or unparseable response."],
                    raw_response=raw_response,
                )

        created = self._write_files_from_response(files, task)

        import re
        summary = ""
        m = re.search(r'"summary"\s*:\s*"([^"]+)"', raw_response)
        if m:
            summary = m.group(1)

        return AgentResult(
            success=True,
            files_created=created,
            output=summary or f"Blockchain task '{task.task}' completed. {len(created)} files created.",
            raw_response=raw_response,
        )

    def _build_task_prompt(self, task) -> str:
        """Construct a detailed LLM prompt for a blockchain task.

        Args:
            task: Task object with description fields.

        Returns:
            Formatted prompt string with Solidity-specific context.
        """
        return f"""You are building production-ready blockchain smart contracts and Web3 code.

TASK: {task.task}

DETAILED REQUIREMENTS:
{task.description}

TECHNOLOGY REQUIREMENTS:
- Solidity ^0.8.20 for smart contracts
- Hardhat for development framework (hardhat.config.js)
- OpenZeppelin contracts for security (import from @openzeppelin/contracts)
- Foundry tests (*.t.sol) with forge-std
- ethers.js v6 for any frontend Web3 integration
- Include deployment scripts (scripts/deploy.js or script/Deploy.s.sol)
- Include a hardhat.config.js with networks (hardhat, polygon, mainnet)
- Include package.json with all Node.js dependencies

EXPECTED FILE STRUCTURE (adapt as needed):
- contracts/<ContractName>.sol    (main smart contract)
- contracts/interfaces/I<Name>.sol (interface definitions)
- test/<ContractName>.t.sol       (Foundry tests)
- scripts/deploy.js               (Hardhat deployment script)
- hardhat.config.js               (Hardhat configuration)
- package.json                    (Node.js dependencies)
- .env.example                    (environment variables for deployment)
- README.md                       (contract documentation and deployment guide)

{self._build_file_response_format()}"""
