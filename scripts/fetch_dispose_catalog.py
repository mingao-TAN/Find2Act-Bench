"""List available assets and create balanced task slots."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("B1K_ASSETS", Path(os.environ.get("B1K_DATA_PATH", ROOT / "data")) / "behavior-1k-assets"))


def episode_protocol(directory):
    directory = Path(directory).resolve()
    for parent in [directory, *directory.parents]:
        path = parent / "protocol.json"
        if path.is_file():
            return read(path)
    return read(ROOT / "configs/fetch_dispose_v0.json")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def stable_seed(scene, category, seed):
    return int(hashlib.sha256(f"{scene}/{category}/{seed}".encode()).hexdigest()[:8], 16)


def inventory_assets(protocol):
    inventory = {"scope": "On-disk metadata, not physics validation", "scenes": {}, "objects": {}}
    for category in list(protocol["categories"]) + protocol["bin_categories"]:
        rows = []
        for directory in sorted((ASSETS / "objects" / category).glob("*")):
            metadata = directory / "misc/metadata.json"
            if not metadata.is_file():
                continue
            value = read(metadata)
            usd = directory / "usd" / f"{directory.name}.encrypted.usd"
            rows.append({"model": directory.name, "bbox_size": value.get("bbox_size"),
                         "meta_links": value.get("meta_links", {}),
                         "usd_exists": usd.is_file()})
        inventory["objects"][category] = rows
    for scene in protocol["development_scenes"] + protocol["test_scene_candidates"]:
        path = ASSETS / "scenes" / scene / "json" / f"{scene}_best.json"
        value = read(path)
        objects = value["objects_info"]["init_info"]
        counts = Counter(row["args"].get("category") for row in objects.values())
        supports = []
        for name, row in objects.items():
            args = row["args"]
            if args.get("category") in protocol["support_categories"]:
                supports.append({"name": name, "category": args["category"],
                                 "model": args["model"], "rooms": args.get("in_rooms", [])})
        inventory["scenes"][scene] = {"scene_file": str(path),
                                      "object_count": len(objects), "category_counts": dict(counts),
                                      "support_candidates": supports}
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/fetch_dispose_v0.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = read(args.config)
    inventory = inventory_assets(protocol)
    save(out / "protocol.json", protocol)
    save(out / "asset_inventory.json", inventory)
    slots = []
    for scene in protocol["test_scene_candidates"]:
        for category, text in protocol["categories"].items():
            for seed in protocol["layout_seeds"]:
                slots.append({"episode_id": f"{scene}__{category}__{seed}", "split": "test_candidate",
                              "scene": scene, "category": category, "layout_seed": seed,
                              "generation_seed": stable_seed(scene, category, seed),
                              "instruction": f"Find the {text} and put it into the trash can.",
                              "status": "awaiting_generation", "robot_tested": False})
    expected = len(protocol["test_scene_candidates"])*len(protocol["categories"])*len(protocol["layout_seeds"])
    assert len(slots) == expected and len({s["episode_id"] for s in slots}) == expected
    save(out / "episode_slots.json", slots)
    save(out / "summary.json", {"slots": len(slots), "physically_validated": 0,
                               "robot_tested": 0,
                               "scene_counts": dict(Counter(s["scene"] for s in slots)),
                               "category_counts": dict(Counter(s["category"] for s in slots))})
    print(json.dumps({"output": str(out), "slots": len(slots), "robot_tested": 0}))


if __name__ == "__main__":
    main()
