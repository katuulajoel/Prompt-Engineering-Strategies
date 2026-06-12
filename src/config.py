"""
Configuration file for the Prompt Engineering Toolkit.
DO NOT MODIFY THIS FILE.
"""

import os

# API Configuration for OpenAI
API_CONFIG = {
    "api_key": os.environ.get("OPENAI_API_KEY", ""),
    "base_url": os.environ.get("OPENAI_API_BASE", ""),
    "model": "gpt-5-mini"
}

# Valid sentiment categories
SENTIMENT_CATEGORIES = ["Positive", "Negative", "Mixed", "Neutral"]

# Few-shot example limits (3-5 for faster completion)
MIN_EXAMPLES = 3
MAX_EXAMPLES = 5

# Chain-of-thought configuration
COT_REASONING_MARKERS = [
    "Step 1:", "Step 2:", "Step 3:", "Step 4:", "Step 5:",
    "First,", "Second,", "Third,", "Finally,"
]

