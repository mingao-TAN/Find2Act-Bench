"""Check one navigation floor from installed metadata and loaded floor geometry."""
import argparse
import re
from fetch_dispose_catalog import ASSETS, read, save


def metadata_check(scene_name, tolerance=.25):
    folder = ASSETS / "scenes" / scene_name
    levels = sorted(int(re.fullmatch(r"floor_trav_(\d+)\.png", p.name)[1])
                    for p in (folder / "layout").iterdir()
                    if re.fullmatch(r"floor_trav_(\d+)\.png", p.name))
    scene = read(folder / "json" / f"{scene_name}_best.json")
    floors, stairs = [], []
    for name, obj in scene["objects_info"]["init_info"].items():
        args = obj["args"]
        if args.get("category") in ("stairs", "staircase"):
            stairs.append(name)
        if args.get("category") != "floors":
            continue
        meta = read(ASSETS / "objects/floors" / args["model"] / "misc/metadata.json")
        pose = scene["state"]["registry"]["object_registry"][name]["root_link"]
        x,y,z,w = pose["ori"]
        rz = [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
        scale = args.get("scale", [1.,1.,1.])
        # DatasetObject.scaled_bbox_center_offset = -scale * base_link_offset.
        top = pose["pos"][2] + sum(-rz[i]*scale[i]*meta["base_link_offset"][i]
                                  +abs(rz[i])*scale[i]*meta["bbox_size"][i]/2 for i in range(3))
        floors.append(dict(name=name, top_z_m=top))
    tops = [f["top_z_m"] for f in floors]
    passed = bool(levels == [0] and tops and not stairs and max(abs(z) for z in tops) <= tolerance)
    return dict(scene=scene_name, navigation_floor_ids=levels, stair_objects=stairs,
                floor_top_z_range_m=[min(tops),max(tops)] if tops else None,
                floor_object_count=len(floors), tolerance_m=tolerance, metadata_passed=passed,
                meaning="One navigation level near z=0; floor pieces are rooms, not separate storeys.")


def runtime_check(scene, tolerance=.25):
    tops = [float(o.aabb[1][2]) for o in scene.objects if o.category == "floors"]
    stairs = [o.name for o in scene.objects if o.category in ("stairs", "staircase")]
    levels = len(scene.trav_map.floor_map)
    passed = bool(levels == 1 and tops and not stairs and max(abs(z) for z in tops) <= tolerance)
    result = dict(navigation_floor_count=levels, floor_object_count=len(tops), stair_objects=stairs,
                  floor_top_z_range_m=[min(tops),max(tops)] if tops else None,
                  tolerance_m=tolerance, runtime_passed=passed)
    if not passed:
        raise ValueError(f"Scene fails the single-floor check: {result}")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True);p.add_argument("--output", required=True)
    args=p.parse_args();protocol=read(args.config)
    rows=[metadata_check(s) for s in protocol["test_scene_candidates"]]
    report=dict(total=len(rows), passed=sum(r["metadata_passed"] for r in rows),
                scope="Installed asset metadata; runtime floor geometry checked during generation/loading", scenes=rows)
    save(args.output,report)
    print({k:v for k,v in report.items() if k!="scenes"})
    if report["passed"]!=report["total"]:raise SystemExit(1)


if __name__=="__main__":main()
