"""
Find which NVIDIA embedding models your key can really use right now, and test the reranker.

A model can show up in your key's model list and still answer "410 Gone" (retired)
or "404", so this sends each candidate one tiny request and reports what happened.

    python scripts/find_embedding.py

Then put the first working name, and the dimension it prints, in config/config.yaml
under embeddings.model and embeddings.dimension. Costs almost nothing.
"""

import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()

from openai import OpenAI

from ai_research_assistant.config.configuration import ConfigurationManager

PREFERRED = [
    "nvidia/nemotron-3.5-embed-1b",
    "nvidia/nemotron-3.5-embed-8b",
    "nvidia/nemotron-3-embed-1b",
    "nvidia/llama-3.2-nv-embedqa-1b-v2",
    "nvidia/llama-3.2-nv-embedqa-1b-v1",
    "nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1",
    "nvidia/llama-nemotron-embed-1b-v2",
    "nvidia/llama-nemotron-embed-vl-1b-v2",
    "nvidia/nv-embedqa-e5-v5",
    "nvidia/nv-embed-v1",
    "baai/bge-m3",
]


def short(error: Exception) -> str:
    return str(error)[:90].encode("ascii", "replace").decode()


def try_model(client: OpenAI, name: str):
    """Return (dimension, note) if the model answers both query and passage requests."""
    for input_type in ("query", "passage"):
        reply = client.embeddings.create(
            model=name,
            input=["What optimizer was used for training?"],
            extra_body={"input_type": input_type},
        )
        dimension = len(reply.data[0].embedding)
    return dimension


def main() -> int:
    config = ConfigurationManager().get_embedding_config()
    api_key = os.environ.get(config.api_key_env_var)
    if not api_key:
        print(f"{config.api_key_env_var} is not set. Add it to .env.")
        return 1

    client = OpenAI(api_key=api_key, base_url=config.api_base_url, timeout=30.0, max_retries=0)

    try:
        listed = sorted(model.id for model in client.models.list())
    except Exception as error:
        print(f"Could not list models: {short(error)}")
        listed = []

    embed_like = [name for name in listed if "embed" in name.lower() or "embedqa" in name.lower()]
    candidates = list(PREFERRED) + [name for name in embed_like if name not in PREFERRED]

    print(f"Currently configured: {config.model} (dimension {config.dimension})")
    print(f"Trying {len(candidates)} embedding model(s) with a tiny request each ...\n")

    working = []
    for name in candidates:
        start = time.perf_counter()
        try:
            dimension = try_model(client, name)
            working.append((name, dimension))
            print(f"  WORKS  {name:<52} dimension {dimension:<6} {time.perf_counter() - start:4.1f}s")
        except Exception as error:
            print(f"  fails  {name:<52} {short(error)}")

    print()
    if working:
        name, dimension = working[0]
        print("Put this in config/config.yaml:")
        print(f"  embeddings.model: {name}")
        print(f"  embeddings.dimension: {dimension}")
        if len(working) > 1:
            print("Other working options: " + ", ".join(f"{n} ({d})" for n, d in working[1:6]))
    else:
        print("No embedding model responded. Open https://build.nvidia.com, pick an embedding model, click 'Try API' once to enable it for your account, then run this again.")

    print("\nReranker check:")
    reranking = ConfigurationManager().get_reranking_config()
    rerank_key = os.environ.get(reranking.api_key_env_var)
    if not rerank_key:
        print(f"  {reranking.api_key_env_var} is not set, skipped.")
    else:
        try:
            response = requests.post(
                reranking.api_base_url,
                headers={"Authorization": f"Bearer {rerank_key}", "Accept": "application/json"},
                json={
                    "model": reranking.model,
                    "query": {"text": "optimizer"},
                    "passages": [{"text": "Adam was used."}, {"text": "The sky is blue."}],
                    "truncate": "END",
                },
                timeout=30,
            )
            if response.ok:
                print(f"  WORKS  {reranking.model}")
            else:
                print(f"  fails  {reranking.model}  HTTP {response.status_code}  {response.text[:90]!r}")
        except Exception as error:
            print(f"  fails  {reranking.model}  {short(error)}")

    return 0 if working else 1


if __name__ == "__main__":
    sys.exit(main())
