# Prompt Engineering Strategies Challenge

## Overview

Your team's customer support chatbot is producing inconsistent results because it uses only basic prompting. You need to implement three fundamental prompting strategies to improve response quality across different scenarios.

## Problem Statement

Modern AI applications rely on well-crafted prompts to generate accurate, useful responses. Different scenarios require different prompting strategies. You will implement three fundamental approaches: zero-shot (clear instructions without examples), few-shot (learning from examples), and chain-of-thought (step-by-step reasoning).

The system has 3 critical missing implementations affecting:

- Simple classification tasks lacking clear instructions
- Complex tasks needing examples to establish patterns
- Reasoning-heavy tasks requiring step-by-step guidance

## Files to Fix

- `src/prompt_strategies.py`: Implement ZeroShotStrategy.build_prompt() method
- `src/prompt_strategies.py`: Implement FewShotStrategy.build_prompt() with validation
- `src/prompt_strategies.py`: Implement ChainOfThoughtStrategy.build_prompt() with reasoning

## Success Criteria

Your implementation will be evaluated on these criteria:

- **Correctness**: All 10 structure validation tests pass
- **Zero-shot quality**: Prompts are clear and direct without examples
- **Few-shot validation**: Example count checked (3-5), ValueError raised for invalid counts
- **Chain-of-thought quality**: Prompts explicitly request step-by-step reasoning
- **Test passage**: Minimum 10/13 tests passing (77% threshold)
- **Production readiness**: Code handles edge cases and follows best practices

## Time Limit

30 minutes

## Dataset

The challenge uses a **constant dataset** located in `data/examples.json`. This ensures all candidates work with identical data for fair evaluation.

**Dataset Features:**

- `text`: Input text snippets (customer feedback, reviews)
- `sentiment`: Classification labels (Positive, Negative, Mixed, Neutral)

**Dataset Stats:** 7 sentiment examples covering various feedback types

## Three Tasks

### Task 1: `src/prompt_strategies.py` - ZeroShotStrategy

**Issue:** The `build_prompt()` method for zero-shot prompting is incomplete. Zero-shot prompting relies on clear instructions without examples, but the current implementation does not build properly formatted prompts.

**Why this matters:** Zero-shot prompting is the fastest and most cost-effective approach for straightforward tasks. When instructions are clear, models can perform well without examples, saving API tokens and reducing latency.

**Requirements:**

- Include the task description from `self.task_description`
- Clearly specify the expected output format
- Add the input text to analyze
- Keep it simple and direct
- Do NOT include any examples

---

### Task 2: `src/prompt_strategies.py` - FewShotStrategy

**Issue:** The `build_prompt()` method for few-shot prompting is incomplete. Few-shot prompting teaches models through examples, but there is no validation or formatting of the examples.

**Why this matters:** Few-shot prompting improves accuracy for tasks where the desired output format or reasoning pattern is not obvious. Examples demonstrate expectations, reducing ambiguity and improving consistency.

**Requirements:**

- Validate that `self.examples` has 3-5 items (raise `ValueError` if not)
- Include all examples in a consistent format
- Clearly separate examples from the new input
- Format each example with both input and expected output
- Use constants `MIN_EXAMPLES` and `MAX_EXAMPLES` from config

---

### Task 3: `src/prompt_strategies.py` - ChainOfThoughtStrategy

**Issue:** The `build_prompt()` method for chain-of-thought prompting is incomplete. Chain-of-thought prompting elicits detailed reasoning, but the current implementation does not request step-by-step thinking.

**Why this matters:** Chain-of-thought prompting improves accuracy for complex tasks like analysis, debugging, or multi-step problem solving. Explicit reasoning requests make the model's thought process visible and more reliable.

**Requirements:**

- Include the task description from `self.task_description`
- Add the input to analyze
- Explicitly request step-by-step reasoning
- Use phrases like "Let's think through this step by step"
- Include keywords: "step", "reasoning", or "think"

---
# Prompt-Engineering-Strategies
