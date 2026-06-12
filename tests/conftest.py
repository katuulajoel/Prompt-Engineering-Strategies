"""
Pytest configuration and shared fixtures
"""

import sys
import json
from pathlib import Path
import pytest

# Add src directory to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))


@pytest.fixture
def sentiment_examples():
    """
    Fixture providing sentiment examples for testing.
    
    Returns:
        List of sentiment example dictionaries
    """
    data_path = Path(__file__).parent.parent / "data" / "examples.json"
    with open(data_path, 'r') as f:
        data = json.load(f)
        return data['sentiment_examples']


@pytest.fixture
def extra_examples():
    """
    Fixture providing extra sentiment examples for testing.
    
    Returns:
        List of extra sentiment example dictionaries
    """
    data_path = Path(__file__).parent.parent / "data" / "examples.json"
    with open(data_path, 'r') as f:
        data = json.load(f)
        return data['extra_examples']


@pytest.fixture
def sentiment_categories():
    """
    Fixture providing valid sentiment categories.
    
    Returns:
        List of valid sentiment category strings
    """
    from config import SENTIMENT_CATEGORIES
    return SENTIMENT_CATEGORIES


@pytest.fixture
def api_available():
    """
    Fixture checking if API is available for testing.
    
    Returns:
        Boolean indicating if OPENAI_API_KEY is set
    """
    import os
    return bool(os.environ.get("OPENAI_API_KEY", ""))


@pytest.fixture
def zero_shot_test_cases():
    """
    Fixture providing test cases for zero-shot evaluation.
    
    Returns:
        List of test case dictionaries with input and expected sentiment
    """
    return [
        {
            "input": "This product exceeded all my expectations! Amazing quality.",
            "expected": "Positive"
        },
        {
            "input": "Terrible experience. Would not recommend to anyone.",
            "expected": "Negative"
        },
        {
            "input": "The interface is great but performance is disappointing.",
            "expected": "Mixed"
        }
    ]


@pytest.fixture
def few_shot_test_cases():
    """
    Fixture providing test cases for few-shot evaluation.
    
    Returns:
        List of test case dictionaries
    """
    return [
        {
            "input": "Outstanding framework with excellent documentation.",
            "expected": "Positive"
        },
        {
            "input": "Some features work well, others need improvement.",
            "expected": "Mixed"
        }
    ]


@pytest.fixture
def cot_test_cases():
    """
    Fixture providing code samples for chain-of-thought evaluation.
    
    Returns:
        List of test case dictionaries with code and expected issues
    """
    return [
        {
            "code": "def login(username, password):\n    query = f\"SELECT * FROM users WHERE name='{username}' AND pass='{password}'\"\n    return db.execute(query)",
            "expected_issues": ["SQL injection", "f-string", "string formatting"]
        },
        {
            "code": "def process_data(user_input):\n    eval(user_input)\n    return True",
            "expected_issues": ["eval", "code injection", "arbitrary code execution"]
        }
    ]
