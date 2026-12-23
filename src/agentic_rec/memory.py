"""Dynamic preference memory.

Keeps a weight per attribute value (e.g. region=Ireland). Clicks raise the
weights of the clicked item's attributes, skips lower them slightly, and all
weights decay each turn so the memory follows interests that change over time.
"""
from collections import defaultdict

from .catalog import ATTRIBUTES


class PreferenceMemory:
    def __init__(self, decay: float = 0.85, click_gain: float = 1.0, skip_penalty: float = 0.15):
        self.decay, self.click_gain, self.skip_penalty = decay, click_gain, skip_penalty
        self.weights: dict[tuple[str, str], float] = defaultdict(float)
        self.history: list[dict] = []

    def update(self, shown: list[dict], clicked_ids: set[str]) -> None:
        for key in list(self.weights):
            self.weights[key] *= self.decay
        for item in shown:
            delta = self.click_gain if item["id"] in clicked_ids else -self.skip_penalty
            for attr in ATTRIBUTES:
                self.weights[(attr, item[attr])] += delta
        self.history.append({"shown": [i["id"] for i in shown], "clicked": sorted(clicked_ids)})

    def score(self, item: dict) -> float:
        return sum(self.weights.get((a, item[a]), 0.0) for a in ATTRIBUTES)

    def top(self, n: int = 4) -> list[tuple[str, str, float]]:
        ranked = sorted(self.weights.items(), key=lambda kv: -kv[1])
        return [(a, v, round(w, 2)) for (a, v), w in ranked[:n] if w > 0]

    def summary(self) -> str:
        top = self.top()
        if not top:
            return "No preferences learned yet."
        return "; ".join(f"{a}={v} (weight {w})" for a, v, w in top)
