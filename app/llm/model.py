import os
from dotenv import load_dotenv
from langchain_groq import Groq

load_dotenv()

def get_llm():

    api_key = os.getenv("Groq_key")

    if not api_key:
        raise ValueError("Groq API key not found in environment variables.")

    llm = Groq(
        model = "chaopenai/gpt-oss-20b",
        temperature = 0.7,
        api_key = api_key
    )

    return llm