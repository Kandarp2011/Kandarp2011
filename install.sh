#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# AI Company Framework - Installation Script
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

BOLD='\033[1m'
CYAN='\033[0;36m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
RESET='\033[0m'

echo -e "${BOLD}${CYAN}"
echo "  ╔══════════════════════════════════════╗"
echo "  ║     AI Company Framework Setup       ║"
echo "  ╚══════════════════════════════════════╝"
echo -e "${RESET}"

# ── Check Python version ──────────────────────────────────────────────────────
echo -e "${CYAN}Checking Python version...${RESET}"
PYTHON=$(command -v python3 || command -v python || true)
if [ -z "$PYTHON" ]; then
    echo -e "${RED}ERROR: Python 3 not found. Please install Python 3.10+${RESET}"
    exit 1
fi

PYTHON_VERSION=$($PYTHON --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
PYTHON_MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 10 ]); then
    echo -e "${RED}ERROR: Python 3.10+ required. Found: $PYTHON_VERSION${RESET}"
    exit 1
fi

echo -e "${GREEN}✓ Python $PYTHON_VERSION found${RESET}"

# ── Create virtual environment ────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo -e "\n${CYAN}Creating virtual environment...${RESET}"
    $PYTHON -m venv .venv
    echo -e "${GREEN}✓ Virtual environment created at .venv/${RESET}"
else
    echo -e "${YELLOW}⚠ Virtual environment already exists at .venv/${RESET}"
fi

# ── Activate and install ──────────────────────────────────────────────────────
echo -e "\n${CYAN}Activating virtual environment and installing dependencies...${RESET}"

# shellcheck disable=SC1091
source .venv/bin/activate

echo -e "${CYAN}Upgrading pip...${RESET}"
pip install --upgrade pip --quiet

echo -e "${CYAN}Installing requirements...${RESET}"
pip install -r requirements.txt

echo -e "${CYAN}Installing ai-company CLI...${RESET}"
pip install -e . --quiet

echo -e "\n${GREEN}✓ Installation complete!${RESET}"

# ── Copy .env if not exists ───────────────────────────────────────────────────
if [ ! -f ".env" ] && [ -f ".env.example" ]; then
    cp .env.example .env
    echo -e "${YELLOW}⚠  Created .env from .env.example - add your API keys!${RESET}"
fi

# ── Post-install instructions ─────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Next steps:${RESET}"
echo -e "  1. ${CYAN}Edit config.yaml${RESET} - set your LLM provider and API key"
echo -e "  2. ${CYAN}source .venv/bin/activate${RESET} - activate the virtual environment"
echo -e "  3. ${CYAN}ai-company agents${RESET} - list available agents"
echo -e "  4. ${CYAN}ai-company start \"Build a REST API for a todo app\"${RESET} - start building!"
echo ""
echo -e "${BOLD}Available providers:${RESET} openrouter | gemini | nim | groq | together"
echo ""
echo -e "${BOLD}Example commands:${RESET}"
echo -e "  ${CYAN}ai-company start \"Build a SaaS dashboard with React and FastAPI\"${RESET}"
echo -e "  ${CYAN}ai-company start \"Build a REST API\" --provider groq${RESET}"
echo -e "  ${CYAN}ai-company start \"Build an e-commerce app\" --dry-run${RESET}"
echo -e "  ${CYAN}ai-company status${RESET}"
echo -e "  ${CYAN}ai-company workspace${RESET}"
echo ""
