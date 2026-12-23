from agentic_rec.catalog import load_catalog
from agentic_rec.evaluate import run
from agentic_rec.graph import PersonalizationAgent


def test_agent_turn_returns_five_items():
    agent = PersonalizationAgent(load_catalog(), use_llm=False)
    out = agent.turn("Irish census records")
    assert len(out["recommendations"]) == 5


def test_memory_learns_from_clicks():
    agent = PersonalizationAgent(load_catalog(), use_llm=False)
    first = agent.turn("records for my family tree")
    clicked = {first["recommendations"][0]["id"]}
    agent.turn("more like that", {"shown": first["recommendations"], "clicked": clicked})
    assert agent.memory.top(1)


def test_evaluation_runs_offline():
    res = run(n_users=3, turns=4, use_llm=False)
    assert set(res) == {"baseline_no_memory", "agent_with_memory"}
