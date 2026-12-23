"""LLM-as-a-judge for recommendation lists.

With an LLM configured, the judge scores how well a list fits the user's
stated request and known preferences (1-5). Offline, a rubric based on the
simulated user's hidden interests stands in, so the pipeline still runs.
"""
from .llm import chat, llm_available, parse_json

JUDGE_PROMPT = """You are grading a recommendation list for a family-history user.
User request: {request}
What the user cares about right now: {interests}
Recommended items:
{items}
Score from 1 (unhelpful) to 5 (excellent) for relevance and variety.
Return JSON: {{"score": <1-5>, "reason": "<one sentence>"}}"""


def judge(request: str, interests: dict, items: list[dict], use_llm: bool | None = None) -> dict:
    use_llm = llm_available() if use_llm is None else use_llm
    if use_llm:
        listing = "\n".join(f"- {i['title']} ({i['topic']})" for i in items)
        out = parse_json(chat(JUDGE_PROMPT.format(request=request, interests=interests, items=listing),
                              system="You are a strict evaluator. Reply with JSON only."))
        return {"score": float(out.get("score", 0)), "reason": out.get("reason", "")}
    hits = sum(i["region"] == interests["region"] for i in items)
    variety = len({i["record_type"] for i in items}) / max(len(items), 1)
    score = 1 + 3 * hits / max(len(items), 1) + variety
    return {"score": round(min(score, 5.0), 2), "reason": "rubric fallback (no LLM configured)"}
