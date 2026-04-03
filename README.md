# ⚡ LLM Benchmark Dashboard

A production-ready tool for comparing LLM models side-by-side on **latency**, **cost**, and **output quality** — the metrics that actually matter in production AI systems.

![Dashboard Preview](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?style=flat-square&logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

## Why I Built This

When building production LLM systems, choosing the right model isn't just about quality — it's about the **cost × latency × quality tradeoff**. This dashboard makes that tradeoff visible and measurable.

You enter one prompt. It fires at every selected model **concurrently**, then gives you a clean breakdown of:
- Which model responded fastest (latency in ms)
- Which model cost the least (calculated from live token usage)
- How many tokens per second each model produced
- The actual responses, side by side

## Features

- **Concurrent benchmarking** — all selected models run in parallel using `asyncio`, minimizing wall-clock time
- **Real cost calculation** — uses actual token counts from each API response × published pricing
- **OpenRouter** — one API key routes to OpenAI and Anthropic models via [OpenRouter](https://openrouter.ai/) (OpenAI-compatible chat completions)
- **Interactive charts** — latency, cost, token usage, and tokens/second visualizations
- **Session history** — stores last 50 benchmarks in memory for comparison
- **Clean REST API** — all data available via `/api/benchmark`, `/api/history`, `/api/models`

## Tech Stack

- **Backend**: Python, FastAPI, asyncio, httpx
- **Frontend**: Vanilla JS + Chart.js (no build step, loads instantly)
- **APIs**: OpenRouter (`/v1/chat/completions`)
- **Deploy**: Hugging Face Spaces (or any Python host)

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/CynthiaOmovoiye/llm-benchmark-dashboard
cd llm-benchmark-dashboard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your OpenRouter API key
cp .env.example .env
# Edit .env: OPENROUTER_API_KEY (or reuse OPENAI_API_KEY with your OpenRouter key)

# 4. Run
python main.py
# → Open http://localhost:7860
```

## API Reference

```
POST /api/benchmark
{
  "prompt": "Explain RAG in 2 sentences",
  "models": ["gpt-4o-mini", "claude-haiku-4-5-20251001"],
  "system_prompt": "You are a helpful assistant.",
  "max_tokens": 500
}

GET  /api/models     → list available models with pricing metadata
GET  /api/history    → last 20 benchmark runs
DELETE /api/history  → clear session history
```

## Key Design Decisions

**Why asyncio + httpx instead of sequential requests?**
Sequential requests would add each model's latency to the total wait time. Using `asyncio.gather()` fires all requests concurrently — 3 models that each take 1 second complete in ~1 second total, not 3.

**Why embed the frontend in FastAPI instead of a separate React app?**
For a benchmarking tool, zero-dependency deployment matters. A single `python main.py` spins up both API and UI. No build step, no CORS config, easier to deploy to Hugging Face Spaces.

**Why store history in memory?**
This is a developer tool, not a multi-user SaaS. In-memory is simpler, faster, and appropriate. A persistent version would use SQLite or Redis.

## Pricing Reference

| Model | Input ($/1M tokens) | Output ($/1M tokens) |
|-------|--------------------|--------------------|
| GPT-4o | $2.50 | $10.00 |
| GPT-4o Mini | $0.15 | $0.60 |
| GPT-3.5 Turbo | $0.50 | $1.50 |
| Claude Haiku 4.5 (via OpenRouter) | ~$1.00 | ~$5.00 |
| Claude Sonnet 4.5 | ~$3.00 | ~$15.00 |

*Pricing as of April 2026. Check provider docs for current rates.*

## Author

Built by **Cynthia Omovoiye** — AI Engineer specializing in production LLM systems, RAG pipelines, and agentic workflows.

- [LinkedIn](https://www.linkedin.com/in/cynthia-omovoiye-469568184)
- [Portfolio](https://cynthia-omovoiye-portfolio.netlify.app)

## License

MIT
