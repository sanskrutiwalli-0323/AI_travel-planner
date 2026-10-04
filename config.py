import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, default)
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return value


TAVILY_API_KEY = _env("TAVILY_API_KEY")
AVIATION_STACK_API_KEY = _env("AVIATION_STACK_API_KEY")
OPENWEATHER_API_KEY = _env("OPENWEATHER_API_KEY")
DATABASE_URL = _env("DATABASE_URL")
GROQ_MODEL = _env("GROQ_MODEL") or "openai/gpt-oss-20b"


def get_llm():
    api_key = _env("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to your .env file or environment before running the app."
        )

    return ChatGroq(
        model=GROQ_MODEL,
        api_key=api_key,
        temperature=0,
        max_tokens=2000,
    )