"""
Test Suite for Zero-Shot Prompting Strategy

Tests organized by type:
- Structural tests (3): Basic structure, requirements, and format validation
- LLM evaluation tests (2): Quality validation using LLM-as-judge
"""

import sys
from pathlib import Path
import pytest

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from prompt_strategies import ZeroShotStrategy

# ============================================================================
# EASY TESTS
# ============================================================================

def test_zero_shot_basic_structure():
    """
    Test that zero-shot prompt contains task description and input.
    """
    strategy = ZeroShotStrategy("Classify the sentiment as Positive, Negative, Mixed, or Neutral.")
    prompt = strategy.build_prompt("I love this product!")
    
    assert len(prompt) > 30, "Prompt should be substantial"
    assert "I love this product!" in prompt, "Prompt should contain the input text"
    assert "sentiment" in prompt.lower(), "Prompt should mention sentiment classification"

# ============================================================================
# MEDIUM TESTS
# ============================================================================

def test_zero_shot_output_format(sentiment_categories):
    """
    Test that prompt specifies output format clearly.
    """
    strategy = ZeroShotStrategy("Classify the sentiment as Positive, Negative, Mixed, or Neutral.")
    prompt = strategy.build_prompt("Interesting product")
    
    has_categories = any(cat in prompt for cat in sentiment_categories)
    has_classification_mention = "classification" in prompt.lower() or "sentiment" in prompt.lower()
    
    assert has_categories or has_classification_mention, \
        "Prompt should specify output format or mention classification/sentiment"

# ============================================================================
# LLM EVALUATION TESTS
# ============================================================================

@pytest.mark.asyncio
async def test_zero_shot_llm_eval_correctness(api_available, zero_shot_test_cases):
    """
    Test that zero-shot prompt produces correct classifications using LLM-as-judge.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_zero_shot_quality
    
    strategy = ZeroShotStrategy("Classify the sentiment as Positive, Negative, Mixed, or Neutral.")
    
    # Test with a clearly positive input
    test_case = zero_shot_test_cases[0]  # Positive example
    prompt = strategy.build_prompt(test_case["input"])
    
    passed, reason = await evaluate_zero_shot_quality(prompt, test_case["input"], test_case["expected"])
    
    assert passed, f"Zero-shot prompt failed LLM evaluation. Reason: {reason}\nPrompt: {prompt[:200]}..."


@pytest.mark.asyncio
async def test_zero_shot_llm_eval_no_contamination(api_available):
    """
    Test that zero-shot prompt contains no examples or training hints.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_zero_shot_no_contamination
    
    strategy = ZeroShotStrategy("Classify the sentiment as Positive, Negative, Mixed, or Neutral.")
    prompt = strategy.build_prompt("This is a test input")
    
    passed, reason = await evaluate_zero_shot_no_contamination(prompt)
    
    assert passed, f"Zero-shot prompt contains examples or contamination. Reason: {reason}\nPrompt: {prompt[:200]}..."

