from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_config


def main() -> int:
    config = get_config()
    if not config.has_openai_key:
        print("OPENAI_API_KEY is not set. Create .env from .env.example.")
        return 2
    try:
        from openai import OpenAI

        client = OpenAI(api_key=config.openai_api_key, timeout=20.0, max_retries=0)
        response = client.chat.completions.create(
            model=config.openai_model,
            temperature=0,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=5,
        )
        print(response.choices[0].message.content)
        return 0
    except KeyboardInterrupt:
        print("OpenAI smoke test interrupted.")
        return 130
    except Exception as exc:
        print(f"OpenAI smoke test failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
