import os
import requests
import time
import random

from dotenv import load_dotenv
from inference import build_prompt


load_dotenv()

API_URL = "https://openrouter.ai/api/v1/chat/completions"


def run_api_inference(
    question,
    model,
    temperature=0.2,
    seed=42,
    max_tokens=512
):

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise ValueError("OpenRouter API key not found")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": build_prompt(question)
            }
        ],
        "max_tokens": max_tokens,
        "reasoning": {
            "effort": "low"
        },
        "provider": {
            "require_parameters": True
        }
    }

    # Claude Opus 5.5 does not advertise support
    # for temperature or seed.
    if not model.startswith("anthropic/"):
        payload["temperature"] = temperature
        payload["seed"] = seed

    max_retries = 6

    for attempt in range(max_retries):

        # Pace Gemini requests conservatively.
        if model.startswith("google/"):
            time.sleep(3.2)

        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=120
        )

        if response.status_code != 429:
            break

        if attempt == max_retries - 1:
            break

        retry_after = response.headers.get("Retry-After")

        try:
            delay = float(retry_after)
        except (TypeError, ValueError):
            delay = min(60, 5 * (2 ** attempt))

        delay = max(1, delay) + random.uniform(0.5, 1.5)

        print(
            f"Rate limit reached. Retrying in "
            f"{delay:.1f} seconds...",
            flush=True
        )

        time.sleep(delay)

    if not response.ok:
        print(f"API status code: {response.status_code}")
        print(f"API error: {response.text}")

    response.raise_for_status()

    data = response.json()

    choice = data["choices"][0]

    return {
        "content": choice["message"].get("content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "model": data.get("model"),
        "provider": data.get("provider"),
        "response_id": data.get("id"),
        "request_settings": {
            key: value
            for key, value in payload.items()
            if key != "messages"
        },
    }