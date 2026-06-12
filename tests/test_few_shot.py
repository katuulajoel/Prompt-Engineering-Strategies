"""
Test Suite for Few-Shot Prompting Strategy

Tests organized by type:
- Structural tests (4): Basic structure, example presence, and validation
- LLM evaluation tests (2): Quality validation using LLM-as-judge
"""

import sys
from pathlib import Path
import pytest

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from prompt_strategies import FewShotStrategy
from config import MIN_EXAMPLES, MAX_EXAMPLES

# ============================================================================
# EASY TESTS
# ============================================================================

def test_few_shot_valid_count(sentiment_examples):
    """
    Test that few-shot prompt builds successfully with 3-5 examples.
    """
    valid_examples = sentiment_examples[:4]  # Use 4 examples
    strategy = FewShotStrategy("Classify sentiment", valid_examples)
    prompt = strategy.build_prompt("This is amazing!")
    
    assert len(prompt) > 50, "Few-shot prompt should be substantial with examples"


def test_few_shot_examples_present(sentiment_examples):
    """
    Test that examples appear in the generated prompt.
    """
    valid_examples = sentiment_examples[:4]
    strategy = FewShotStrategy("Classify sentiment", valid_examples)
    prompt = strategy.build_prompt("This is amazing!")
    
    example_count = sum(1 for ex in valid_examples if ex["text"] in prompt)
    assert example_count >= 3, f"Prompt should contain at least 3 examples (found {example_count})"

# ============================================================================
# MEDIUM TESTS
# ============================================================================

def test_few_shot_reject_too_few(sentiment_examples):
    """
    Test that ValueError is raised when fewer than 3 examples provided.
    """
    few_examples = sentiment_examples[:2]  # Only 2 examples
    strategy = FewShotStrategy("Classify sentiment", few_examples)
    
    with pytest.raises(ValueError) as exc_info:
        strategy.build_prompt("Test")
    
    error_msg = str(exc_info.value)
    assert "3" in error_msg or "few" in error_msg.lower(), \
        "ValueError should mention minimum of 3 examples"


def test_few_shot_reject_too_many(sentiment_examples, extra_examples):
    """
    Test that ValueError is raised when more than 5 examples provided.
    """
    many_examples = sentiment_examples + extra_examples  # 7 examples total
    strategy = FewShotStrategy("Classify sentiment", many_examples)
    
    with pytest.raises(ValueError) as exc_info:
        strategy.build_prompt("Test")
    
    error_msg = str(exc_info.value)
    assert "5" in error_msg or "many" in error_msg.lower(), \
        "ValueError should mention maximum of 5 examples"

# ============================================================================
# LLM EVALUATION TESTS
# ============================================================================

@pytest.mark.asyncio
async def test_few_shot_llm_eval_learning(api_available, sentiment_examples, few_shot_test_cases):
    """
    Test that few-shot prompt effectively teaches pattern through examples.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_few_shot_quality
    
    valid_examples = sentiment_examples[:4]
    strategy = FewShotStrategy("Classify the sentiment based on the examples below.", valid_examples)
    
    # Test with a clear example
    test_case = few_shot_test_cases[0]
    prompt = strategy.build_prompt(test_case["input"])
    
    passed, reason = await evaluate_few_shot_quality(prompt, test_case["input"], valid_examples)
    
    assert passed, f"Few-shot prompt failed LLM evaluation. Reason: {reason}\nPrompt (first 300 chars): {prompt[:300]}..."


@pytest.mark.asyncio
async def test_few_shot_llm_eval_consistency(api_available, sentiment_examples):
    """
    Test that few-shot examples are formatted consistently.
    """
    if not api_available:
        pytest.skip("OPENAI_API_KEY not set")
    
    from llm_evaluator import evaluate_few_shot_consistency
    
    valid_examples = sentiment_examples[:4]
    strategy = FewShotStrategy("Classify the sentiment based on the examples below.", valid_examples)
    prompt = strategy.build_prompt("Test input for format checking")
    
    passed, reason = await evaluate_few_shot_consistency(prompt, valid_examples)
    
    assert passed, f"Few-shot examples are not consistently formatted. Reason: {reason}\nPrompt (first 400 chars): {prompt[:400]}..."

