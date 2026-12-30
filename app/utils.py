import json
import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError
from flask_jwt_extended import verify_jwt_in_request, get_jwt
from functools import wraps
from flask import jsonify


def get_openai_client():
    """Return an OpenAI-compatible client configured for OpenRouter."""
    load_dotenv()
    api_key = (
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPENROUTER_API_KEY_KU")
        or os.getenv("OPENAI_API_KEY")
    )
    base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    default_headers = {
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://vocareapi.tech"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "Vocare Backend"),
    }
    return OpenAI(base_url=base_url, api_key=api_key, default_headers=default_headers)


def get_ai_model(default="nvidia/nemotron-3-ultra-550b-a55b:free"):
    """Return the configured AI model name."""
    load_dotenv()
    return os.getenv("API_MODEL", default)


def get_embedding_model_name():
    """Return local SentenceTransformer directory in container, or HF repo ID locally."""
    local_path = "/app/models/all-MiniLM-L6-v2"
    if os.path.isdir(local_path):
        return local_path
    return os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def create_chat_completion(messages, temperature=None, model=None, reasoning_effort=None):
    """Call Chat Completions via OpenRouter and strip <think> blocks if present."""
    client = get_openai_client()
    target_model = model or get_ai_model()
    kwargs = {"model": target_model, "messages": messages}

    if temperature is not None:
        kwargs["temperature"] = temperature
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort

    for attempt in range(2):
        try:
            completion = client.chat.completions.create(**kwargs)
            break
        except (RateLimitError, APIConnectionError):
            if attempt == 1:
                raise
            time.sleep(2)

    if completion.choices and completion.choices[0].message.content:
        cleaned = re.sub(
            r"<think>.*?</think>",
            "",
            completion.choices[0].message.content,
            flags=re.DOTALL,
        ).strip()
        completion.choices[0].message.content = cleaned

    return completion


def flatten_to_text(value):
    """Convert nested dict/list values from LLM into clean readable Indonesian text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            flat_v = flatten_to_text(v)
            if not flat_v:
                continue
            label = str(k).replace("_", " ").strip().capitalize()
            parts.append(f"{label}: {flat_v}")
        return "; ".join(parts)
    if isinstance(value, list):
        parts = [flatten_to_text(item) for item in value]
        return ", ".join(p for p in parts if p)
    return str(value).strip()


def normalize_string_list(value):
    """Ensure an LLM list field is always a clean list of readable strings."""
    if value is None:
        return []
    if isinstance(value, list):
        return [flatten_to_text(item) for item in value if flatten_to_text(item)]
    text = flatten_to_text(value)
    return [text] if text else []


def parse_llm_json(raw_text):
    """Strip markdown fences/tokens and parse JSON robustly even with surrounding text."""
    cleaned = re.sub(r"<\｜begin▁of▁sentence｜>", "", (raw_text or "")).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def role_required(*required_roles):
    def wrapper(fn):
        @wraps(fn)
        def decorator(*args, **kwargs):
            verify_jwt_in_request()
            claims = get_jwt()  

            if claims.get("role") not in required_roles:
                return jsonify({"error": "Forbidden, role not allowed"}), 403

            return fn(*args, **kwargs)
        return decorator
    return wrapper
