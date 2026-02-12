**Project Name:** Adaptive Sentinel Router (CLI)

**Version:** 1.1

**Owner:** Jiajun (Nick) Huo

**Date:** 2026-02-11

**Infrastructure Provider:** [Concentrate AI](https://docs.concentrate.ai/api-reference/introduction)

---

## 1. Executive Summary

The **Adaptive Sentinel Router** is a "Self-Healing" AI Gateway designed to optimize cost and latency for LLM applications. It operates as a Command Line Interface (CLI) tool that intelligently routes user queries to the most appropriate model.

Unlike static routers, Sentinel uses a **Hybrid Architecture**:

1. **Edge-First:** Uses a local, lightweight embedding model (`bge-small`) for <5ms intent classification.
2. **Oracle-Fallback:** If the local router is uncertain (low confidence), it calls the **Concentrate AI API** to access a "Teacher Model" (e.g., Claude 3.5 Sonnet) to classify the intent.
3. **Active Learning:** The system automatically updates its local vector index with the Teacher's decision, ensuring the expensive API call is never made twice for the same type of query.

## 2. Infrastructure: Concentrate AI Integration

**Critical Dependency:** This project relies entirely on **Concentrate AI** (`app.concentrate.ai`) for model inference. We do not manage direct keys for OpenAI or Anthropic; all traffic flows through Concentrate's unified API gateway.

### 2.1 API Configuration

* **Base URL:** `https://api.concentrate.ai/v1` (Subject to verification via Docs).
* **Authentication:** Bearer Token via `CONCENTRATE_API_KEY` environment variable.
* **SDK/Protocol:** Standard HTTP REST or OpenAI-compatible SDK (if supported).

### 2.2 Model Strategy (The "Tiered" Approach)

We utilize Concentrate's aggregation layer to access specific models for specific tiers:

| Tier | Role | Concentrate Model ID | Usage Scenario |
| --- | --- | --- | --- |
| **Tier 1 (Fast)** | **Executor** | `openai/gpt-4o-mini` | Simple chat, summarization, high-speed tasks. |
| **Tier 2 (Strong)** | **Executor / Teacher** | `anthropic/claude-3-5-sonnet` | Complex coding, reasoning, and **Intent Classification (Oracle)**. |
| **Tier 3 (Backup)** | **Failover** | `meta/llama-3-70b-instruct` | Used if Tier 1/2 returns 5xx errors. |

## 3. User Experience & Workflow

### 3.1 The "Claude Code" Experience

The UI must be a polished, interactive CLI using the `rich` library.

**User Journey:**

1. **Init:** User runs `python app.py`.
2. **Auth Check:** System verifies `CONCENTRATE_API_KEY` is present.
3. **Input:** User types a query: *"Write a Python script to parse a CSV."*
4. **Routing Visualization:**
* *UI:* Displays a spinner: `[Thinking] Analyzing intent locally...`
* *Result:* `[Router] Intent: 'Coding' (Confidence: 0.92) -> Routing to Claude-3.5-Sonnet`.


5. **Execution:** System calls Concentrate API.
6. **Response:** Streams the markdown response to the terminal.
7. **Footer Stats:** Displays **Token Usage** and **Estimated Savings** (compared to routing everything to Claude).

### 3.2 The "Self-Healing" Workflow (Active Learning)

When the user asks an ambiguous question (e.g., *"What is the meaning of life?"*):

1. **Local Miss:** Router detects low confidence (< 0.6).
2. **Escalation:** UI updates: `[Learning] Confidence low. Asking Teacher (Concentrate AI)...`
3. **Oracle Call:** System sends the prompt to `anthropic/claude-3-5-sonnet` via Concentrate AI with a classification prompt.
4. **Update:** The system saves the new query-intent pair to `router_config.json` and rebuilds the in-memory vector index.
5. **Future Proof:** The next time a similar question is asked, it routes locally/instantly.

## 4. Technical Architecture

### 4.1 Core Components

1. **`router_engine/`**:
* **`vector_store.py`**: Manages `sentence-transformers/all-MiniLM-L6-v2` or `bge-small-en-v1.5` and `numpy` cosine similarity calculations.
* **`intents.json`**: The persistent storage for learned intents.


2. **`api_client/`**:
* **`concentrate.py`**: A wrapper around `httpx`. Handles retries, timeouts, and error parsing specific to Concentrate AI.


3. **`ui/`**:
* `rich` console implementation for formatted output.



### 4.2 Data Flow

```mermaid
graph TD
    A[User Query] --> B{Local Vector Router};
    B -- High Confidence --> C[Select Model Tier];
    B -- Low Confidence --> D[Call Concentrate API (Oracle)];
    D --> E[Claude Classifies Intent];
    E --> F[Update Local JSON & Vectors];
    F --> C;
    C --> G[Call Concentrate API (Executor)];
    G --> H[Return Response];

```

## 5. Engineering Constraints & Trade-offs

### 5.1 Latency

* **Constraint:** Concentrate API calls add network latency.
* **Solution:** We minimize API calls by doing routing *locally*. We only pay the latency cost during the "Learning" phase.

### 5.2 Reliability

* **Constraint:** External APIs can fail.
* **Solution:** Implement a `ReliableClient` class. If `concentrate.ai` returns a 503 or 429, wait exponentially and retry. (Bonus: Switch model ID in the payload if a specific provider is down).

## 6. Success Metrics

1. **Routing Accuracy:** >90% of coding tasks correctly routed to Claude; >90% of chitchat routed to GPT-4o-mini.
2. **Cost Reduction:** Demonstrate (via UI logs) that the session cost is <50% of a "Claude-only" session.
3. **Developer Experience:** The tool handles API errors gracefully without crashing.

## 7. Deliverables

* **Git Repo:** Clean, modular Python code.
* **README.md:** Explaining the "Active Learning" architecture and Concentrate integration.
* **Screenshots:** Showing the CLI in "Learning Mode" vs. "Fast Mode".
