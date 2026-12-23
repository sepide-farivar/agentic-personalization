"""LLM access through any OpenAI-compatible endpoint (vLLM, Ollama, etc.).

Set LLM_BASE_URL and LLM_MODEL to use a real model. Without them the project
falls back to deterministic rules, so tests and evaluations run offline.
"""
import json
import os
import urllib.request


def llm_available() -> bool:
    return bool(os.getenv("LLM_BASE_URL") and os.getenv("LLM_MODEL"))


def chat(prompt: str, system: str = "You are a helpful assistant.", temperature: float = 0.0) -> str:
    body = json.dumps({
        "model": os.environ["LLM_MODEL"],
        "temperature": temperature,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
    }).encode()
    req = urllib.request.Request(
        os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {os.getenv('LLM_API_KEY', 'none')}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())["choices"][0]["message"]["content"]


def parse_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1]) if start != -1 else {}
