"""Talk to a running Folio server with the official OpenAI Python SDK.

Start a server first: uvicorn folio.server.app:fake_app --factory
Then run:            python scripts/demo_client.py ["your question"]
"""

from __future__ import annotations

import sys

from openai import OpenAI


def main(question: str, base_url: str = "http://localhost:8000/v1") -> None:
    client = OpenAI(base_url=base_url, api_key="not-needed")  # Folio doesn't check keys
    messages = [{"role": "user", "content": question}]

    print("streaming: ", end="", flush=True)
    stream = client.chat.completions.create(model="folio", messages=messages, stream=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()

    reply = client.chat.completions.create(model="folio", messages=messages)
    print("in one piece:", reply.choices[0].message.content)
    print("usage:", reply.usage)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Hello!")
