"""
LLM-based evaluation for prompt engineering strategies.

This module provides evaluation functions that use an LLM-as-judge approach
to validate prompt quality and effectiveness beyond simple string matching.
"""

import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from api_client import call_llm


def parse_evaluation_result(eval_response: str) -> Tuple[bool, str]:
    """
    Parse LLM evaluation response to extract pass/fail and reason.
    
    Args:
        eval_response: Raw response from evaluation LLM
    
    Returns:
        Tuple of (passed: bool, reason: str)
    """
    eval_response = eval_response.strip()
    
    # Check for PASS/FAIL
    passed = "PASS" in eval_response.upper() and "FAIL" not in eval_response.upper()
    
    # Extract reason
    reason = eval_response
    if "Reason:" in eval_response:
        reason = eval_response.split("Reason:", 1)[1].strip()
    elif "PASS" in eval_response.upper() or "FAIL" in eval_response.upper():
        # Remove the PASS/FAIL prefix to get just the reason
        lines = eval_response.split('\n')
        reason_lines = [line for line in lines if not line.strip().upper().startswith(('PASS', 'FAIL'))]
        if reason_lines:
            reason = '\n'.join(reason_lines).strip()
    
    return passed, reason


async def evaluate_zero_shot_quality(
    candidate_prompt: str, 
    test_input: str,
    expected_sentiment: str = None
) -> Tuple[bool, str]:
    """
    Evaluate zero-shot prompt quality using LLM-as-judge.
    
    Args:
        candidate_prompt: The zero-shot prompt to evaluate
        test_input: Input text for testing
        expected_sentiment: Expected sentiment classification (optional)
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        # Execute candidate's prompt
        response = await call_llm(candidate_prompt)
        
        # Build evaluation prompt
        eval_prompt = f"""Evaluate this zero-shot prompt for sentiment classification.

CANDIDATE'S PROMPT:
{candidate_prompt}

RESPONSE RECEIVED:
{response}

Evaluation Criteria:
1. Does the response contain ONLY a valid sentiment (Positive, Negative, Mixed, or Neutral)?
2. Is the candidate's prompt clear and unambiguous?
3. Does the candidate's prompt avoid providing examples (zero-shot requirement)?
4. Is the input text properly included in the prompt?

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"


async def evaluate_zero_shot_no_contamination(candidate_prompt: str) -> Tuple[bool, str]:
    """
    Verify zero-shot prompt contains no examples or hints.
    
    Args:
        candidate_prompt: The zero-shot prompt to evaluate
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        eval_prompt = f"""Analyze this zero-shot prompt to check if it contains any examples or training data.

PROMPT TO ANALYZE:
{candidate_prompt}

Check:
1. Does this prompt include ANY example inputs and outputs?
2. Does it contain phrases like "Here are examples" or "For instance"?
3. Does it show sample classifications before asking for the actual classification?

A valid zero-shot prompt should ONLY have:
- Task description
- Output format specification
- The input to classify
- NO examples whatsoever

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"


async def evaluate_few_shot_quality(
    candidate_prompt: str,
    test_input: str,
    examples: List[Dict[str, Any]]
) -> Tuple[bool, str]:
    """
    Evaluate few-shot prompt quality using LLM-as-judge.
    
    Args:
        candidate_prompt: The few-shot prompt to evaluate
        test_input: Input text for testing
        examples: List of examples that should be in the prompt
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        # Execute candidate's prompt
        response = await call_llm(candidate_prompt)
        
        # Build evaluation prompt
        eval_prompt = f"""Evaluate this few-shot prompt for sentiment classification.

CANDIDATE'S PROMPT:
{candidate_prompt}

RESPONSE RECEIVED:
{response}

NUMBER OF EXAMPLES PROVIDED: {len(examples)}

Evaluation Criteria:
1. Are all {len(examples)} examples formatted consistently?
2. Does the response show the model learned the pattern from examples?
3. Is the output format correct and matches the examples?
4. Are the examples clearly separated from the new input to classify?

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"


async def evaluate_few_shot_consistency(
    candidate_prompt: str,
    examples: List[Dict[str, Any]]
) -> Tuple[bool, str]:
    """
    Verify few-shot examples are formatted consistently.
    
    Args:
        candidate_prompt: The few-shot prompt to evaluate
        examples: List of examples that should be in the prompt
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        eval_prompt = f"""Analyze this few-shot prompt for format consistency.

PROMPT TO ANALYZE:
{candidate_prompt}

Expected {len(examples)} examples with this structure:
- Input text
- Corresponding sentiment/output

Check:
1. Are all examples formatted in the same way?
2. Is there a clear, consistent structure (e.g., "Text: ... Sentiment: ...")?
3. Can you easily identify where each example starts and ends?
4. Are all example texts present in the prompt?

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"


async def evaluate_chain_of_thought_quality(
    candidate_prompt: str,
    test_input: str,
    expected_issues: List[str] = None
) -> Tuple[bool, str]:
    """
    Evaluate chain-of-thought prompt quality using LLM-as-judge.
    
    Args:
        candidate_prompt: The CoT prompt to evaluate
        test_input: Input code/text for analysis
        expected_issues: List of issues that should be identified (optional)
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        # Execute candidate's prompt
        response = await call_llm(candidate_prompt)
        
        expected_str = ""
        if expected_issues:
            expected_str = f"\nExpected issues to identify: {', '.join(expected_issues)}"
        
        # Build evaluation prompt
        eval_prompt = f"""Evaluate this chain-of-thought prompt for code analysis.

CANDIDATE'S PROMPT:
{candidate_prompt}

RESPONSE RECEIVED:
{response}{expected_str}

Evaluation Criteria:
1. Does the response show step-by-step reasoning?
2. Are security vulnerabilities identified (e.g., SQL injection)?
3. Is the analysis logical and complete?
4. Does the prompt explicitly request step-by-step thinking?

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"


async def evaluate_chain_of_thought_reasoning(candidate_prompt: str, test_input: str) -> Tuple[bool, str]:
    """
    Verify chain-of-thought prompt produces step-by-step reasoning.
    
    Args:
        candidate_prompt: The CoT prompt to evaluate
        test_input: Input code/text for analysis
    
    Returns:
        Tuple of (passed: bool, explanation: str)
    """
    try:
        # Execute candidate's prompt
        response = await call_llm(candidate_prompt)
        
        eval_prompt = f"""Analyze this response to check if it demonstrates step-by-step reasoning.

ORIGINAL PROMPT:
{candidate_prompt}

RESPONSE TO EVALUATE:
{response}

Check:
1. Does the response break down the analysis into clear steps?
2. Are reasoning steps numbered or clearly delineated?
3. Does it show the thinking process, not just conclusions?
4. Does the original prompt explicitly request step-by-step reasoning?

Respond with exactly: PASS or FAIL
Then on a new line: Reason: [brief explanation]"""

        evaluation = await call_llm(eval_prompt)
        return parse_evaluation_result(evaluation)
        
    except Exception as e:
        return False, f"Evaluation failed: {str(e)}"

