"""
Test Suite for Chain-of-Thought Prompting Strategy

Tests organized by type:
- Structural tests (3): Reasoning request, input inclusion, and prompt length
- LLM evaluation tests (2): Quality validation using LLM-as-judge
"""

import sys
from pathlib import Path
import pytest

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from prompt_strategies import ChainOfThoughtStrategy

# ============================================================================
# EASY TESTS
# ============================================================================

def test_cot_has_reasoning_request():
    """
    Test that CoT prompt requests step-by-step reasoning.
    """
    strategy = ChainOfThoughtStrategy("Analyze this code for bugs")
    code = "def login(u, p): return db.execute(f'SELECT * FROM users WHERE user={u}')"
    prompt = strategy.build_prompt(code)
    
    has_reasoning = (
        "step" in prompt.lower() or 
        "reasoning" in prompt.lower() or 
        "think" in prompt.lower()
    )
    
    assert has_reasoning, \
        "CoT prompt should request step-by-step reasoning (include 'step', 'reasoning', or 'think')"


def test_cot_includes_input():
    """
    Test that CoT prompt includes the input code/text.
    """
    strategy = ChainOfThoughtStrategy("Analyze this code for bugs")
    code = "def login(u, p): return db.execute(f'SELECT * FROM users WHERE user={u}')"
    prompt = strategy.build_prompt(code)
    
    assert code in prompt or "login" in prompt, \
        "Prompt should include the input code or key parts of it"

# ============================================================================
# MEDIUM TESTS
# ============================================================================

def test_cot_sufficient_length():
    """
    Test that CoT prompt is detailed enough to guide reasoning.
    """
    strategy = ChainOfThoughtStrategy("Analyze this code for bugs")
    code = "def login(u, p): return db.execute(f'SELECT * FROM users WHERE user={u}')"
    prompt = strategy.build_prompt(code)
    
    assert len(prompt) > 50, \
        "CoT prompt should be detailed enough to guide reasoning (>50 characters)"

# ============================================================================
# LLM EVALUATION TESTS
# ============================================================================

@pytest.mark.asyncio
async def test_cot_llm_eval_reasoning_present(api_available, cot_test_cases):
    """
    Test that CoT prompt produces actual step-by-step reasoning in output.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_chain_of_thought_reasoning
    
    strategy = ChainOfThoughtStrategy("Analyze this code for security vulnerabilities")
    
    # Use the SQL injection example
    test_case = cot_test_cases[0]
    prompt = strategy.build_prompt(test_case["code"])
    
    passed, reason = await evaluate_chain_of_thought_reasoning(prompt, test_case["code"])
    
    assert passed, f"Chain-of-thought prompt failed to produce step-by-step reasoning. Reason: {reason}\nPrompt (first 300 chars): {prompt[:300]}..."


@pytest.mark.asyncio
async def test_cot_llm_eval_issue_identification(api_available, cot_test_cases):
    """
    Test that CoT prompt identifies critical security issues.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_chain_of_thought_quality
    
    strategy = ChainOfThoughtStrategy("Analyze this code for security vulnerabilities")
    
    # Use the SQL injection example
    test_case = cot_test_cases[0]
    prompt = strategy.build_prompt(test_case["code"])
    
    passed, reason = await evaluate_chain_of_thought_quality(
        prompt, 
        test_case["code"], 
        test_case["expected_issues"]
    )
    
    assert passed, f"Chain-of-thought prompt failed to identify critical issues. Reason: {reason}\nPrompt (first 300 chars): {prompt[:300]}..."

