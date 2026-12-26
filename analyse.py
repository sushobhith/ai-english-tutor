"""Public entry point used by the Telegram handler."""
from dotenv import load_dotenv

import llm

load_dotenv()


def get_completion(input_text, model=None):
    if model is None:
        return llm.get_completion(input_text)
    return llm.get_completion(input_text, model=model)
