"""Simulated users for offline evaluation.

Each user has hidden interests (weights over attribute values) that drift
partway through the session, the way a researcher moves from one branch of a
family to the next. The user writes a vague request each turn and clicks the
shown items whose hidden utility is high.
"""
import random

from .catalog import ATTRIBUTES

REQUESTS = ["show me records that could help with my family tree",
            "what should I look at next",
            "find more records like the ones I liked",
            "any new collections for my research"]


class SimulatedUser:
    def __init__(self, catalog: list[dict], seed: int, drift_at: int = 6):
        self.rng = random.Random(seed)
        values = {a: sorted({i[a] for i in catalog}) for a in ATTRIBUTES}
        self.phases = [self._interests(values), self._interests(values)]
        self.drift_at = drift_at

    def _interests(self, values: dict) -> dict:
        return {"region": self.rng.choice(values["region"]),
                "record_type": self.rng.choice(values["record_type"]),
                "era": self.rng.choice(values["era"])}

    def interests(self, turn: int) -> dict:
        return self.phases[0] if turn < self.drift_at else self.phases[1]

    def utility(self, item: dict, turn: int) -> float:
        want = self.interests(turn)
        return (1.0 * (item["region"] == want["region"])
                + 0.6 * (item["record_type"] == want["record_type"])
                + 0.4 * (item["era"] == want["era"]))

    def request(self, turn: int) -> str:
        return self.rng.choice(REQUESTS)

    def react(self, shown: list[dict], turn: int) -> set[str]:
        clicked = set()
        for item in shown:
            p = min(0.95, 0.05 + 0.45 * self.utility(item, turn))
            if self.rng.random() < p:
                clicked.add(item["id"])
        return clicked
