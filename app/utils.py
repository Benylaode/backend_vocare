import os
from dotenv import load_dotenv
from openai import OpenAI
from flask_jwt_extended import verify_jwt_in_request, get_jwt
from functools import wraps
from flask import jsonify


def get_openai_client():
    """Return an OpenAI client configured from environment variables."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(base_url=base_url, api_key=api_key)
    return OpenAI(api_key=api_key)


def get_ai_model(default="gpt-5.4-mini"):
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
    """Call Chat Completions with model-appropriate reasoning/temperature params."""
    client = get_openai_client()
    target_model = model or get_ai_model()
    kwargs = {"model": target_model, "messages": messages}

    is_reasoning_model = target_model.startswith(("gpt-5", "o1", "o3", "o4"))
    if is_reasoning_model:
        effort = reasoning_effort or os.getenv("REASONING_EFFORT", "low")
        if effort:
            kwargs["reasoning_effort"] = effort
    elif temperature is not None:
        kwargs["temperature"] = temperature

    return client.chat.completions.create(**kwargs)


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
