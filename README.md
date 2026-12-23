# Agentic Personalization for Family-History Discovery

A small research prototype of an **LLM-orchestrated recommender**. Instead of a
single embedding-ranking step, a LangGraph agent keeps a dynamic memory of each
user's preferences, plans what to search for, and calls a retrieval model and a
ranking model as tools. It is evaluated over multi-turn sessions with
**simulated users** whose interests change mid-session, and with an
**LLM-as-a-judge**.

All data is synthetic: a generated catalog of 400 historical record
collections (census, immigration manifests, church registers, ...). No real
customer or genealogy data is used.

## How one turn works

```
feedback from last turn
        |
  update_memory   clicks raise attribute weights, skips lower them, all decay
        |
      plan        LLM (or rules offline) turns request + memory into a search plan
        |
    retrieve      tool: embedding search over the catalog, with optional filters
        |
      rank        tool: retrieval score + preference score, diversified,
        |               with one exploration slot for long-horizon discovery
     explain      LLM writes why the items fit the user
```

## Results (offline mode, 50 simulated users x 12 turns)

| Method | nDCG@5 | Click rate | Judge score (1-5) | nDCG@5 after interest drift |
|---|---|---|---|---|
| Embedding retrieval, no memory | 0.141 | 0.155 | 1.73 | 0.149 |
| Agent with preference memory | 0.254 | 0.235 | 1.90 | 0.176 |

Offline mode uses a TF-IDF retriever and a rubric judge, so these numbers show
the effect of the memory and planning loop, not of an LLM. Rerun with a model
(below) to get LLM planning and LLM-as-a-judge scores.

## Run it

```bash
pip install -r requirements.txt
python data/generate_catalog.py
PYTHONPATH=src python -m pytest -q tests
PYTHONPATH=src python -m agentic_rec.evaluate --users 50 --turns 12
```

### With a real LLM

Any OpenAI-compatible server works, including a local vLLM or Ollama server:

```bash
export LLM_BASE_URL=http://localhost:11434/v1   # Ollama example
export LLM_MODEL=llama3.1:8b
PYTHONPATH=src python -m agentic_rec.evaluate --users 10 --turns 8
```

## Project layout

| File | What it does |
|---|---|
| `src/agentic_rec/graph.py` | LangGraph agent: memory, planner, tool calls, explanation |
| `src/agentic_rec/memory.py` | Decaying preference memory learned from feedback |
| `src/agentic_rec/retriever.py` | Embedding retrieval tool (swap in any sentence encoder) |
| `src/agentic_rec/simulator.py` | Simulated users with drifting hidden interests |
| `src/agentic_rec/judge.py` | LLM-as-a-judge with an offline rubric fallback |
| `src/agentic_rec/evaluate.py` | Baseline vs agent comparison over multi-turn sessions |

## Next steps

- Replace TF-IDF with a sentence-embedding model and a FAISS index
- Train a two-tower ranker on simulated clicks and expose it as a tool
- Let the planner choose between several tools (search, filter, ask a clarifying question)
