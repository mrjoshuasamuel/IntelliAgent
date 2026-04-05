import json
import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResponse:
    answer: str
    model: str
    provider: str


async def query_gemini(prompt: str, api_key: str, model: str = "gemini-2.0-flash") -> LLMResponse:
    """Call Google Gemini API."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 1024},
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return LLMResponse(answer=text, model=model, provider="gemini")


async def query_claude(prompt: str, api_key: str, model: str = "claude-sonnet-4-20250514") -> LLMResponse:
    """Call Anthropic Claude API."""
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    text = data["content"][0]["text"]
    return LLMResponse(answer=text, model=model, provider="claude")


async def query_ollama(prompt: str, base_url: str = "http://localhost:11434", model: str = "llama3.2") -> LLMResponse:
    """Call Ollama API. Uses /api/chat (works with both local and cloud models)."""
    url = f"{base_url}/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.3},
    }

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = data["message"]["content"]
    return LLMResponse(answer=text, model=model, provider="ollama")


def build_rag_prompt(question: str, chunks: list[dict]) -> str:
    """Build a RAG prompt from retrieved chunks."""
    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        file_name = chunk["file_path"].replace("\\", "/").split("/")[-1]
        context_parts.append(
            f"[{i}] {file_name} (lines {chunk['start_line']}-{chunk['end_line']}, {chunk['language']}):\n"
            f"```\n{chunk['text'].strip()}\n```"
        )

    context = "\n\n".join(context_parts)

    return (
        "You are a knowledgeable coding assistant. Answer the question based on the code context provided below. "
        "Reference specific files and line numbers when relevant. Be concise and accurate.\n\n"
        f"## Code Context\n\n{context}\n\n"
        f"## Question\n\n{question}\n\n"
        "## Answer"
    )


async def query_llm(
    prompt: str,
    provider: str,
    api_key: str = "",
    model: str = "",
    ollama_url: str = "http://localhost:11434",
) -> LLMResponse:
    """Route to the correct LLM provider."""
    if provider == "gemini":
        return await query_gemini(prompt, api_key, model or "gemini-2.0-flash")
    elif provider == "claude":
        return await query_claude(prompt, api_key, model or "claude-sonnet-4-20250514")
    elif provider == "ollama":
        return await query_ollama(prompt, ollama_url, model or "llama3.2")
    else:
        raise ValueError(f"Unknown provider: {provider}")
