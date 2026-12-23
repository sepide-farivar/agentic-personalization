"""Compare a memory-less baseline with the agent over multi-turn sessions.

Metrics, averaged over simulated users and turns:
  nDCG@5        ranking quality against each user's hidden utility
  click rate    share of shown items the simulated user clicked
  judge score   LLM-as-a-judge (or the offline rubric), 1-5
  post-drift    nDCG@5 only on turns after the user's interests changed
"""
import argparse
import json
import math

from .catalog import load_catalog
from .graph import PersonalizationAgent
from .judge import judge
from .simulator import SimulatedUser


def ndcg(shown: list[dict], user: SimulatedUser, turn: int, catalog: list[dict], k: int = 5) -> float:
    gains = [user.utility(i, turn) for i in shown[:k]]
    dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains))
    ideal = sorted((user.utility(i, turn) for i in catalog), reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def run(n_users: int = 50, turns: int = 12, use_llm: bool | None = None) -> dict:
    catalog = load_catalog()
    results = {}
    for name, use_memory in [("baseline_no_memory", False), ("agent_with_memory", True)]:
        totals = {"ndcg@5": [], "click_rate": [], "judge_score": [], "post_drift_ndcg@5": []}
        for u in range(n_users):
            user = SimulatedUser(catalog, seed=1000 + u)
            agent = PersonalizationAgent(catalog, use_memory=use_memory, use_llm=use_llm)
            feedback = {}
            for t in range(turns):
                request = user.request(t)
                out = agent.turn(request, feedback)
                shown = out["recommendations"]
                clicked = user.react(shown, t)
                score = ndcg(shown, user, t, catalog)
                totals["ndcg@5"].append(score)
                totals["click_rate"].append(len(clicked) / len(shown))
                totals["judge_score"].append(judge(request, user.interests(t), shown, use_llm)["score"])
                if t >= user.drift_at:
                    totals["post_drift_ndcg@5"].append(score)
                feedback = {"shown": shown, "clicked": clicked}
        results[name] = {k: round(sum(v) / len(v), 3) for k, v in totals.items() if v}
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=50)
    ap.add_argument("--turns", type=int, default=12)
    args = ap.parse_args()
    print(json.dumps(run(args.users, args.turns), indent=2))
