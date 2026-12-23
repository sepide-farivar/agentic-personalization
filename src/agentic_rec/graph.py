"""LangGraph agent for personalized recommendations.

One turn runs four nodes:
  update_memory -> plan -> retrieve -> rank -> explain
The planner (an LLM when one is configured) decides what to search for from
the user's request and the preference memory; the retriever and ranker are
traditional models that the agent calls as tools.
"""
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from .catalog import ATTRIBUTES
from .llm import chat, llm_available, parse_json
from .memory import PreferenceMemory
from .retriever import Retriever


class TurnState(TypedDict, total=False):
    user_message: str
    feedback: dict            # {"shown": [...items], "clicked": set of ids} from the previous turn
    plan: dict                # {"query": str, "filters": dict, "explore": bool}
    candidates: list[dict]
    recommendations: list[dict]
    explanation: str


PLANNER_PROMPT = """A user of a family-history site wrote: "{message}"
What we have learned about their preferences: {memory}
Return JSON with keys: "query" (a short search query), "filters" (an object
using only these keys: record_type, region, era, topic; leave it empty unless
the user asked for something specific), and "explore" (true if the user seems
open to new directions)."""


class PersonalizationAgent:
    def __init__(self, catalog: list[dict], k: int = 5, memory_weight: float = 0.35,
                 use_memory: bool = True, use_llm: bool | None = None):
        self.retriever = Retriever(catalog)
        self.memory = PreferenceMemory()
        self.k, self.memory_weight, self.use_memory = k, memory_weight, use_memory
        self.use_llm = llm_available() if use_llm is None else use_llm
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------------
    def _update_memory(self, state: TurnState) -> dict[str, Any]:
        fb = state.get("feedback")
        if self.use_memory and fb and fb.get("shown"):
            self.memory.update(fb["shown"], set(fb.get("clicked", ())))
        return {}

    def _plan(self, state: TurnState) -> dict[str, Any]:
        message = state["user_message"]
        if self.use_llm:
            raw = chat(PLANNER_PROMPT.format(message=message, memory=self.memory.summary()),
                       system="You plan searches for a recommendation agent. Reply with JSON only.")
            plan = parse_json(raw)
            plan["filters"] = {k: v for k, v in (plan.get("filters") or {}).items() if k in ATTRIBUTES}
            plan.setdefault("query", message)
            return {"plan": plan}
        terms = [v for _, v, _ in self.memory.top(3)] if self.use_memory else []
        return {"plan": {"query": " ".join([message, *terms]), "filters": {}, "explore": True}}

    def _retrieve(self, state: TurnState) -> dict[str, Any]:
        plan = state["plan"]
        hits = self.retriever.search(plan["query"], k=60, filters=plan.get("filters") or None)
        if not hits:  # filters too strict: fall back to an open search
            hits = self.retriever.search(plan["query"], k=60)
        return {"candidates": hits}

    def _rank(self, state: TurnState) -> dict[str, Any]:
        cands = state["candidates"]
        top_r = max((c["retrieval_score"] for c in cands), default=1.0) or 1.0
        for c in cands:
            pref = self.memory.score(c) if self.use_memory else 0.0
            c["score"] = c["retrieval_score"] / top_r + self.memory_weight * pref
        ranked = sorted(cands, key=lambda c: -c["score"])
        # Greedy diversification: avoid showing five near-duplicates, and keep one
        # exploration slot so the agent keeps learning beyond the next click.
        picked, seen = [], set()
        for c in ranked:
            key = (c["region"], c["record_type"])
            if key in seen:
                continue
            picked.append(c); seen.add(key)
            if len(picked) == self.k - int(state["plan"].get("explore", False)):
                break
        if state["plan"].get("explore") and len(picked) < self.k:
            known = {v for _, v, _ in self.memory.top(6)}
            novel = [c for c in ranked if c not in picked and c["region"] not in known]
            picked += novel[: self.k - len(picked)] or [c for c in ranked if c not in picked][: self.k - len(picked)]
        return {"recommendations": picked}

    def _explain(self, state: TurnState) -> dict[str, Any]:
        recs = state["recommendations"]
        if self.use_llm:
            listing = "\n".join(f"- {r['title']}" for r in recs)
            text = chat(f"User request: {state['user_message']}\nKnown preferences: "
                        f"{self.memory.summary()}\nRecommended collections:\n{listing}\n"
                        "In two sentences, tell the user why these fit them. Do not invent facts.")
            return {"explanation": text}
        return {"explanation": f"Based on: {self.memory.summary()}"}

    # ---- graph -------------------------------------------------------------
    def _build(self):
        g = StateGraph(TurnState)
        for name, fn in [("update_memory", self._update_memory), ("plan", self._plan),
                         ("retrieve", self._retrieve), ("rank", self._rank),
                         ("explain", self._explain)]:
            g.add_node(name, fn)
        g.set_entry_point("update_memory")
        g.add_edge("update_memory", "plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "rank")
        g.add_edge("rank", "explain")
        g.add_edge("explain", END)
        return g.compile()

    def turn(self, user_message: str, feedback: dict | None = None) -> TurnState:
        return self.graph.invoke({"user_message": user_message, "feedback": feedback or {}})
