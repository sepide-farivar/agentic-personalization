"""Generate a synthetic catalog of historical record collections.

No real customer or genealogy data is used. Every item is built from
random combinations of record type, region, era and topic.
"""
import json
import random
from pathlib import Path

RECORD_TYPES = ["census", "birth records", "marriage records", "death records",
                "immigration manifests", "military service files", "city directories",
                "newspapers", "church registers", "land deeds"]
REGIONS = ["Ireland", "Italy", "Germany", "Mexico", "Sweden", "Poland",
           "New York", "Texas", "Ohio", "California", "Quebec", "Scotland"]
ERAS = ["1800-1850", "1850-1880", "1880-1910", "1910-1940", "1940-1970"]
TOPICS = ["farming families", "port arrivals", "factory workers", "veterans",
          "orphanages", "railroad workers", "coal mining towns", "fishing villages"]


def make_catalog(n_items: int = 400, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for i in range(n_items):
        rtype, region = rng.choice(RECORD_TYPES), rng.choice(REGIONS)
        era, topic = rng.choice(ERAS), rng.choice(TOPICS)
        items.append({
            "id": f"col-{i:04d}",
            "title": f"{region} {rtype}, {era}",
            "record_type": rtype,
            "region": region,
            "era": era,
            "topic": topic,
            "description": (f"Digitized {rtype} from {region} covering {era}, "
                            f"with entries about {topic}."),
        })
    return items


if __name__ == "__main__":
    out = Path(__file__).with_name("catalog.json")
    out.write_text(json.dumps(make_catalog(), indent=1))
    print(f"wrote {out}")
