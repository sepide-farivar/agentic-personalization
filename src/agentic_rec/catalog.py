import json
from pathlib import Path

ATTRIBUTES = ("record_type", "region", "era", "topic")
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "catalog.json"


def load_catalog(path: Path | str = DEFAULT_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        import sys
        sys.path.insert(0, str(path.parent))
        from generate_catalog import make_catalog  # noqa: E402
        return make_catalog()
    return json.loads(path.read_text())


def item_text(item: dict) -> str:
    return f"{item['title']}. {item['description']}"
