#!/usr/bin/env python3
"""
Prompt Engineering Strategies - Main Application

This is the main entry point for the prompt engineering system.
It demonstrates how all components work together.
"""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))


def main():
    """Main application workflow."""
    print()
    print("To run this pipeline, implement the required functions:")
    print("  1. ZeroShotStrategy.build_prompt() in src/prompt_strategies.py")
    print("  2. FewShotStrategy.build_prompt() in src/prompt_strategies.py")
    print("  3. ChainOfThoughtStrategy.build_prompt() in src/prompt_strategies.py")
    print()
    print("Run the tests to verify your implementation:")
    print("  python3 -m pytest")
    print()
    print("Optional: Run API integration tests (requires OPENAI_API_KEY):")
    print("  python3 -m pytest --run-api-tests")
    print()


if __name__ == "__main__":
    main()
