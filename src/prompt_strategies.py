"""
Main implementation file for prompt engineering strategies.
COMPLETE THE TODO SECTIONS IN THIS FILE.
"""

from typing import List, Dict, Any
from config import MIN_EXAMPLES, MAX_EXAMPLES
from api_client import call_llm


class PromptStrategy:
    """Base class for prompt strategies."""
    
    def __init__(self, task_description: str):
        self.task_description = task_description
    
    def build_prompt(self, input_text: str, **kwargs) -> str:
        """Build a prompt based on the strategy. Override in subclasses."""
        raise NotImplementedError("Subclasses must implement build_prompt()")
    
    def execute(self, input_text: str, **kwargs) -> str:
        """
        Build prompt and call LLM.
        
        Args:
            input_text: The input to process
            **kwargs: Additional parameters for prompt building
        
        Returns:
            LLM response
        """
        prompt = self.build_prompt(input_text, **kwargs)
        return call_llm(prompt)


class ZeroShotStrategy(PromptStrategy):
    """
    Zero-shot prompting strategy that uses clear instructions without examples.
    
    Task: Complete the build_prompt() method to create effective zero-shot prompts.
    
    Requirements:
    - Create clear, explicit instructions
    - Include task description
    - Specify expected output format clearly
    - Do NOT include any examples
    """
    
    def build_prompt(self, input_text: str, **kwargs) -> str:
        """
        Build a zero-shot prompt with clear instructions.
        
        Args:
            input_text: The main input to process
            **kwargs: Optional parameters (not used in zero-shot)
        
        Returns:
            A well-structured zero-shot prompt string
        """
        # TODO: Implement zero-shot prompt construction
        # Hints:
        # 1. Start with the task description
        # 2. Add clear instructions about what to do
        # 3. Specify the output format (e.g., "Respond with only: Positive, Negative, Mixed, or Neutral")
        # 4. Add the input text at the end
        # 5. Keep it simple and direct
        
        prompt = f"{self.task_description}\n\n"
        prompt += "Instructions: Analyze the text below and classify its sentiment.\n"
        prompt += "Respond with only one of: Positive, Negative, Mixed, or Neutral\n\n"
        prompt += f"Text: {input_text}\n"
        prompt += "Sentiment:"
        
        return prompt


class FewShotStrategy(PromptStrategy):
    """
    Few-shot prompting strategy that teaches through 3-5 strategic examples.
    
    Task: Complete the build_prompt() method to create effective few-shot prompts.
    
    Requirements:
    - Validate that examples list has 3-5 items (raise ValueError if not)
    - Format all examples consistently
    - Clearly separate examples from the actual input
    """
    
    def __init__(self, task_description: str, examples: List[Dict[str, Any]]):
        super().__init__(task_description)
        self.examples = examples
    
    def build_prompt(self, input_text: str, **kwargs) -> str:
        """
        Build a few-shot prompt with strategic examples.
        
        Args:
            input_text: The main input to process
            **kwargs: Optional parameters
        
        Returns:
            A well-structured few-shot prompt string
        
        Raises:
            ValueError: If examples list has fewer than 3 or more than 5 items
        """
        # TODO: Implement few-shot prompt construction
        # Hints:
        # 1. First, validate example count (must be 3-5)
        # 2. If invalid, raise ValueError with a clear message
        # 3. Start with task description
        # 4. Add "Here are some examples:" or similar
        # 5. Format each example consistently (Text: ... / Sentiment: ...)
        # 6. Add "Now classify:" and the new input
        # 7. End with "Sentiment:" to prompt the answer
        
        # Validate example count
        if len(self.examples) < MIN_EXAMPLES:
            raise ValueError(f"Too few examples: {len(self.examples)}. Minimum required: {MIN_EXAMPLES}")
        if len(self.examples) > MAX_EXAMPLES:
            raise ValueError(f"Too many examples: {len(self.examples)}. Maximum allowed: {MAX_EXAMPLES}")
        
        # Build the prompt
        prompt = f"{self.task_description}\n\n"
        prompt += "Here are some examples:\n\n"
        
        for example in self.examples:
            prompt += f"Text: {example['text']}\n"
            prompt += f"Sentiment: {example['sentiment']}\n\n"
        
        prompt += "Now classify the following text:\n\n"
        prompt += f"Text: {input_text}\n"
        prompt += "Sentiment:"
        
        return prompt


class ChainOfThoughtStrategy(PromptStrategy):
    """
    Chain-of-thought prompting strategy that requires step-by-step reasoning.
    
    Task: Complete the build_prompt() method.
    
    Requirements:
    - Structure prompts to elicit step-by-step reasoning
    - Include explicit instructions to "think step by step"
    """
    
    def build_prompt(self, input_text: str, **kwargs) -> str:
        """
        Build a chain-of-thought prompt that elicits step-by-step reasoning.
        
        Args:
            input_text: The main input to process
            **kwargs: Optional parameters
        
        Returns:
            A well-structured chain-of-thought prompt string
        """
        # TODO: Implement chain-of-thought prompt construction
        # Hints:
        # 1. Start with the task description
        # 2. Add the input text/code to analyze
        # 3. Explicitly ask for step-by-step reasoning
        # 4. Use phrases like "Let's think through this step by step:"
        # 5. You can optionally list specific steps to follow
        
        prompt = f"{self.task_description}\n\n"
        prompt += f"Input to analyze:\n{input_text}\n\n"
        prompt += "Walk through your analysis step by step. First, explain what you notice about the code, then examine each part systematically, and finally summarize your findings.\n\n"
        prompt += "Analysis:"
        
        return prompt