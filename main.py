"""
LLM Cost & Latency Dashboard
A production-ready tool for benchmarking LLM models on cost, speed, and quality.
Author: Cynthia Omovoiye
"""

import asyncio
import time
import json
import os
from datetime import datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="LLM Benchmark Dashboard", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pricing table (USD per 1M tokens, updated April 2026) ─────────────────
# All inference goes through OpenRouter (OpenAI-compatible chat completions).
# `openrouter_model` is the slug from https://openrouter.ai/models
MODELS = {
    "gpt-4o": {
        "provider": "openai",
        "openrouter_model": "openai/gpt-4o",
        "label": "GPT-4o",
        "input_cost":  2.50,   # $ per 1M input tokens
        "output_cost": 10.00,  # $ per 1M output tokens
        "color": "#10a37f",
    },
    "gpt-4o-mini": {
        "provider": "openai",
        "openrouter_model": "openai/gpt-4o-mini",
        "label": "GPT-4o Mini",
        "input_cost":  0.15,
        "output_cost": 0.60,
        "color": "#0ea5e9",
    },
    "gpt-3.5-turbo": {
        "provider": "openai",
        "openrouter_model": "openai/gpt-3.5-turbo",
        "label": "GPT-3.5 Turbo",
        "input_cost":  0.50,
        "output_cost": 1.50,
        "color": "#8b5cf6",
    },
    "claude-haiku-4-5-20251001": {
        "provider": "anthropic",
        # OpenRouter slug (not Anthropic’s dated API id)
        "openrouter_model": "anthropic/claude-haiku-4.5",
        "label": "Claude Haiku 4.5",
        "input_cost":  1.00,   # OpenRouter list ~$1 / $5 per 1M (Apr 2026)
        "output_cost": 5.00,
        "color": "#f59e0b",
    },
    "claude-sonnet-4-5": {
        "provider": "anthropic",
        "openrouter_model": "anthropic/claude-sonnet-4.5",
        "label": "Claude Sonnet 4.5",
        "input_cost":  3.00,
        "output_cost": 15.00,
        "color": "#ef4444",
    },
}

# In-memory history store
benchmark_history = []


# ── Request/Response models ────────────────────────────────────────────────
class BenchmarkRequest(BaseModel):
    prompt: str
    models: list[str]
    system_prompt: Optional[str] = "You are a helpful assistant."
    max_tokens: Optional[int] = 500


class ModelResult(BaseModel):
    model_id: str
    label: str
    provider: str
    color: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    response: str
    error: Optional[str] = None
    tokens_per_second: float


class BenchmarkResponse(BaseModel):
    id: str
    prompt: str
    timestamp: str
    results: list[ModelResult]
    fastest_model: str
    cheapest_model: str
    most_tokens_per_second: str


# ── Benchmark runners ──────────────────────────────────────────────────────
def _openrouter_config() -> tuple[str, str, dict[str, str]]:
    """Base URL (no trailing slash), API key, optional OpenRouter attribution headers."""
    base = (os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY (or OPENAI_API_KEY) for OpenRouter")
    extra: dict[str, str] = {}
    if ref := os.getenv("OPENROUTER_HTTP_REFERER"):
        extra["HTTP-Referer"] = ref
    if title := os.getenv("OPENROUTER_APP_NAME"):
        extra["X-Title"] = title
    return base, key, extra


async def run_openrouter(
    client: httpx.AsyncClient,
    openrouter_model: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
) -> dict:
    base, api_key, extra_headers = _openrouter_config()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        **extra_headers,
    }
    start = time.perf_counter()
    response = await client.post(
        f"{base}/chat/completions",
        headers=headers,
        json={
            "model": openrouter_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
        },
        timeout=60.0,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    if response.status_code != 200:
        raise ValueError(f"OpenRouter error {response.status_code}: {response.text[:200]}")

    data = response.json()
    usage = data["usage"]
    return {
        "latency_ms": latency_ms,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "response": data["choices"][0]["message"]["content"] or "",
    }


async def benchmark_single_model(
    client: httpx.AsyncClient,
    model_id: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
) -> ModelResult:
    meta = MODELS[model_id]
    try:
        raw = await run_openrouter(
            client,
            meta["openrouter_model"],
            prompt,
            system_prompt,
            max_tokens,
        )

        cost = (
            raw["input_tokens"] * meta["input_cost"] / 1_000_000
            + raw["output_tokens"] * meta["output_cost"] / 1_000_000
        )
        tps = raw["output_tokens"] / (raw["latency_ms"] / 1000) if raw["latency_ms"] > 0 else 0

        return ModelResult(
            model_id=model_id,
            label=meta["label"],
            provider=meta["provider"],
            color=meta["color"],
            latency_ms=round(raw["latency_ms"], 1),
            input_tokens=raw["input_tokens"],
            output_tokens=raw["output_tokens"],
            total_tokens=raw["input_tokens"] + raw["output_tokens"],
            cost_usd=round(cost, 6),
            response=raw["response"],
            tokens_per_second=round(tps, 1),
        )
    except Exception as e:
        return ModelResult(
            model_id=model_id,
            label=meta["label"],
            provider=meta["provider"],
            color=meta["color"],
            latency_ms=0,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cost_usd=0,
            response="",
            error=str(e),
            tokens_per_second=0,
        )


# ── API routes ─────────────────────────────────────────────────────────────
@app.get("/api/models")
def list_models():
    return {
        k: {
            "label": v["label"],
            "provider": v["provider"],
            "color": v["color"],
            "openrouter_model": v["openrouter_model"],
        }
        for k, v in MODELS.items()
    }


@app.post("/api/benchmark", response_model=BenchmarkResponse)
async def run_benchmark(req: BenchmarkRequest):
    invalid = [m for m in req.models if m not in MODELS]
    if invalid:
        raise HTTPException(400, f"Unknown models: {invalid}")
    if not req.prompt.strip():
        raise HTTPException(400, "Prompt cannot be empty")

    async with httpx.AsyncClient() as client:
        tasks = [
            benchmark_single_model(client, m, req.prompt, req.system_prompt, req.max_tokens)
            for m in req.models
        ]
        results = await asyncio.gather(*tasks)

    successful = [r for r in results if not r.error]
    fastest = min(successful, key=lambda r: r.latency_ms).model_id if successful else ""
    cheapest = min(successful, key=lambda r: r.cost_usd).model_id if successful else ""
    best_tps = max(successful, key=lambda r: r.tokens_per_second).model_id if successful else ""

    result = BenchmarkResponse(
        id=f"bench_{int(time.time())}",
        prompt=req.prompt,
        timestamp=datetime.utcnow().isoformat(),
        results=list(results),
        fastest_model=fastest,
        cheapest_model=cheapest,
        most_tokens_per_second=best_tps,
    )

    benchmark_history.insert(0, result.model_dump())
    if len(benchmark_history) > 50:
        benchmark_history.pop()

    return result


@app.get("/api/history")
def get_history():
    return benchmark_history[:20]


@app.delete("/api/history")
def clear_history():
    benchmark_history.clear()
    return {"message": "History cleared"}


# ── Serve frontend ─────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open("frontend/index.html", "r") as f:
        return f.read()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=True)
