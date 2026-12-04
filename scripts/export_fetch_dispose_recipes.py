"""Export custom placement recipes, without BEHAVIOR snapshots, meshes or maps."""
import argparse
from pathlib import Path
from fetch_dispose_catalog import ROOT, ASSETS, read, save

FIELDS = ["episode_id", "scene", "category", "model", "layout_seed", "instruction",
          "target_name", "bin_name", "bin_model", "support", "target_pose", "bin_pose",
          "robot_pose", "robot_qpos", "search_geodesic_m", "transport_geodesic_m"]


def quaternion_product(a,b):
    """Hamilton product for OmniGibson's xyzw quaternion convention."""
    x,y,z,w=a;u,v,s,t=b
    return [w*u+x*t+y*s-z*v, w*v-x*s+y*t+z*u,
            w*s+x*v-y*u+z*t, w*t-x*u-y*v-z*s]


def background_adjustments(original, generated, support):
    """Export only simulation-induced changes, relative to locally installed assets."""
    adjustments=[]
    for name,current in generated.items():
        if name not in original or "root_link" not in current:continue
        reference=original[name]
        a,b=current["root_link"],reference["root_link"]
        dp=[x-y for x,y in zip(a["pos"],b["pos"])]
        qa,qb=a["ori"],b["ori"]
        dq=min(max(abs(x-y) for x,y in zip(qa,qb)),max(abs(x+y) for x,y in zip(qa,qb)))
        joints=current.get("joint_pos",[]);original_joints=reference.get("joint_pos",[])
        if len(joints)!=len(original_joints):raise ValueError(f"Joint schema changed for {name}")
        dj=[x-y for x,y in zip(joints,original_joints)]
        # The target's support is always restored exactly. Other changes below
        # 0.1 mm / quaternion-component 1e-4 / joint-unit 1e-4 are ignored.
        if name!=support and max([abs(x) for x in dp+dj]+[dq])<=1e-4:continue
        norm=sum(x*x for x in qb)
        inverse=[-qb[0]/norm,-qb[1]/norm,-qb[2]/norm,qb[3]/norm]
        row=dict(name=name,position_delta=dp,orientation_delta=quaternion_product(qa,inverse))
        if dj:row["joint_position_delta"]=dj
        adjustments.append(row)
    return adjustments


def restore_background_values(original, adjustment):
    """Resolve a custom delta against an installed scene; contains no asset data."""
    root=original["root_link"]
    result=dict(position=[x+y for x,y in zip(root["pos"],adjustment["position_delta"])],
                orientation=quaternion_product(adjustment["orientation_delta"],root["ori"]))
    if "joint_position_delta" in adjustment:
        q=original.get("joint_pos",[]);delta=adjustment["joint_position_delta"]
        if len(q)!=len(delta):raise ValueError("Installed asset joint schema differs from the recipe")
        result["joint_positions"]=[x+y for x,y in zip(q,delta)]
    return result


def export_recipes(root, config, output):
    protocol=read(config)
    # A local diagnostic path has no role in the distributable task definition.
    protocol.pop("asset_qa_report",None)
    expected={f"{s}__{c}__{k}" for s in protocol["test_scene_candidates"]
              for c in protocol["categories"] for k in protocol["layout_seeds"]}
    rows=[];references={}
    for path in sorted(Path(root).glob("*/*/episode.json")):
        episode=read(path)
        if episode["episode_id"] in expected:
            row={key:episode[key] for key in FIELDS}
            snapshot=read(path.parent/"scene.json")
            registry=snapshot["state"]["registry"]["object_registry"]
            robot_name=next(n for n in registry if n.startswith("robot_"))
            root=registry[robot_name]["root_link"]
            row["robot_root_pose"]=[root["pos"],root["ori"]]
            scene=episode["scene"]
            if scene not in references:
                references[scene]=read(ASSETS/"scenes"/scene/"json"/f"{scene}_best.json")["state"]["registry"]["object_registry"]
            row["background_adjustments"]=background_adjustments(references[scene],registry,episode["support"])
            rows.append(row)
    ids=[row["episode_id"] for row in rows]
    if set(ids)!=expected or len(ids)!=len(expected):
        raise ValueError(f"Need {len(expected)} unique generated episodes, found {len(ids)}")
    value=dict(format="fetch_dispose_placement_recipes_v2",protocol=protocol,episodes=rows,
               asset_source="Participants install the licensed BEHAVIOR Data Bundle themselves.",
               scope="Custom task placements, simulation-induced placement/joint deltas and object identifiers only; scene assets are installed separately.")
    save(output,value)
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--config",default=str(ROOT/"configs/fetch_dispose_600.json"))
    args=p.parse_args();data=export_recipes(args.root,args.config,args.output)
    print(f"Exported {len(data['episodes'])} placement recipes to {args.output}")


if __name__=="__main__":main()
