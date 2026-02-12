# Adaptive Sentinel Router v1.1

A **Self-Healing AI Gateway** CLI that intelligently routes user queries to the most cost-effective LLM model using local vector-based intent classification with active learning.

## Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│  Local Vector Router │  ← bge-small-en-v1.5 embeddings
│  (< 5ms classify)   │
└────────┬────────────┘
         │
    ┌────┴────┐
    │         │
 High Conf  Low Conf (< 0.6)
    │         │
    │    ┌────▼──────────────┐
    │    │  Oracle / Teacher  │  ← Claude 3.5 Sonnet via Concentrate AI
    │    │  (classify intent) │
    │    └────┬──────────────┘
    │         │
    │    ┌────▼──────────────┐
    │    │  Active Learning   │  ← Updates local intents.json + rebuilds index
    │    └────┬──────────────┘
    │         │
    ▼         ▼
┌─────────────────────┐
│   Select Model Tier  │
│  Tier 1: GPT-4o-mini │  ← Chat, summarization
│  Tier 2: Claude 3.5  │  ← Coding, reasoning
│  Tier 3: Llama 70B   │  ← Failover
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Concentrate AI API  │  ← Unified gateway
└────────┬────────────┘
         │
         ▼
    Streamed Response
    + Session Stats
```

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Set your Concentrate AI API key
export CONCENTRATE_API_KEY=your_key_here

# Run
python app.py
```

## How It Works

### Fast Mode (High Confidence)
The local embedding model classifies the query instantly. No external API call is needed for routing.

```
▶ You: Write a Python script to parse a CSV
  ⟁ Router: Intent: 'coding' (Confidence: 92%) → Routing to Claude-3.5-Sonnet (Strong)
```

### Learning Mode (Low Confidence)
When the router is uncertain, it asks the Teacher Model to classify the intent, then saves the result locally so the same type of query never triggers an oracle call again.

```
▶ You: What is the meaning of life?
  ⟁ Learned: Teacher classified as 'chat' (Tier 1). Index updated for future queries.
  ⟁ Router: Intent: 'chat' (Confidence: 100%) → Routing to GPT-4o-mini (Fast)
```

## Project Structure

```
├── app.py                  # CLI entry point
├── router_engine/
│   ├── vector_store.py     # Local embedding router + active learning
│   └── intents.json        # Persistent intent examples
├── api_client/
│   └── concentrate.py      # Concentrate AI client with retry/failover
├── ui/
│   └── console.py          # Rich CLI interface
└── requirements.txt
```

## Key Features

- **Edge-first routing** — local embeddings for <5ms classification
- **Oracle fallback** — Teacher Model for ambiguous queries
- **Active learning** — learns from every oracle call, never asks twice
- **Tiered model selection** — routes to the cheapest model that can handle the task
- **Automatic failover** — falls back to Tier 3 on API errors
- **Session cost tracking** — shows savings vs. Claude-only routing
