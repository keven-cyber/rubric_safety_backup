#!/usr/bin/env python3
"""Simple API connectivity test using the same base_url and API key as generate_pipeline_new3.py."""

import os
from openai import OpenAI

BASE_URL = "https://www.blueshirtmap.com/v1"
DEFAULT_API_KEY = "sk-aSzKVQHby1uaxkte2tocBvSHPeQL2ad77scaS42rh8FWmKSP"
MODEL_NAME = os.environ.get("API_MODEL", "gpt-5.2")


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY", DEFAULT_API_KEY)
    client = OpenAI(api_key=api_key, base_url=BASE_URL)

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a test assistant. Reply with 'OK' only."},
                {"role": "user", "content": "You are a test assistant. Reply with 'OK' only."},
            ],
            temperature=0.0,
        )
        text = resp.choices[0].message.content
        print("API call success. Response:", text)
    except Exception as e:
        print("API call failed:", type(e).__name__, str(e))
        raise


if __name__ == "__main__":
    main()
