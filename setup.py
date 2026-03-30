"""Setup configuration for AI Company Framework.

Installs the 'ai-company' CLI command globally after:
    pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read long description from README if it exists
readme = Path("README.md")
long_description = readme.read_text(encoding="utf-8") if readme.exists() else ""

# Read requirements
requirements_file = Path("requirements.txt")
requirements = []
if requirements_file.exists():
    with open(requirements_file, "r") as f:
        requirements = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]

setup(
    name="ai-company-framework",
    version="1.0.0",
    author="AI Company Framework",
    description="CLI-based multi-agent AI development system that acts as an AI software company",
    long_description=long_description,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    packages=find_packages(exclude=["workspace", "workspace.*", "plugins"]),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "ai-company=cli:app",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["config.yaml"],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Software Development :: Code Generators",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
