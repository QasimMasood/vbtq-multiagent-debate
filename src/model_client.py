import os
from openai import OpenAI


MODEL_NAME = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")


def generate_response(prompt: str) -> str:
    """Generate a response using the remote vLLM server."""

    base_url = os.getenv("VLLM_BASE_URL")

    if not base_url:
        raise RuntimeError("VLLM_BASE_URL is not configured.")

    client = OpenAI(
        base_url=base_url,
        api_key=os.getenv("VLLM_API_KEY", "EMPTY"),
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=512,
    )

    return response.choices[0].message.content or ""