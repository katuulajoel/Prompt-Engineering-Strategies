"""
OpenAI API client for the Prompt Engineering Toolkit.
DO NOT MODIFY THIS FILE.
"""

import os

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️  Note: openai package not installed. Install with: pip install openai")

from config import API_CONFIG


class LLMClient:
    """Client for interacting with OpenAI API."""
    
    def __init__(self):
        """Initialize the OpenAI client."""
        if OPENAI_AVAILABLE:
            self.client = AsyncOpenAI(
                api_key=API_CONFIG["api_key"],
                base_url=API_CONFIG["base_url"]
            )
        else:
            self.client = None
        
        self.model = API_CONFIG["model"]
    
    async def call_llm(self, prompt: str) -> str:
        """
        Call the LLM with a prompt and return the response.
        
        Args:
            prompt: The prompt to send to the LLM
        
        Returns:
            The LLM's response as a string
        
        Raises:
            Exception: If API call fails or OpenAI not installed
        """
        if not OPENAI_AVAILABLE:
            raise Exception("OpenAI package not installed. Run: pip install openai")
        
        if not API_CONFIG["api_key"]:
            raise Exception("OPENAI_API_KEY not set. Run: export OPENAI_API_KEY='your-key'")
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.choices[0].message.content
        except Exception as e:
            raise Exception(f"LLM API call failed: {str(e)}")


# Global client instance
llm_client = LLMClient()


async def call_llm(prompt: str) -> str:
    """
    Convenience function to call LLM.
    
    Args:
        prompt: The prompt to send
    
    Returns:
        The LLM's response
    """
    return await llm_client.call_llm(prompt)

