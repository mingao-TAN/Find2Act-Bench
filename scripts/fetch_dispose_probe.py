"""Run real scene / receptacle physics QA. Drop diagnostics are NOT robot success."""
import argparse
import copy
import json
import math
import os
import time
import traceback
import itertools
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from omegaconf import OmegaConf
import torch
import omnigibson as og
from omnigibson.macros import gm
from omnigibson.controllers import ControllerView
from omnigibson.object_states import Inside, OnTop
import omnigibson.utils.transform_utils as T
from fetch_dispose_catalog import ROOT, ASSETS, read, save


def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def robot_config():
    source = Path(os.environ.get("B1K_SOURCE", ROOT / "upstream/BEHAVIOR-isaac6"))
    path = source / "OmniGibson/omnigibson/eval/r1pro.yaml"
    if not path.is_file():
        path = Path(og.__file__).resolve().parent / "eval/r1pro.yaml"
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    cfg.pop("eval", None)
    cfg.update(grasping_mode="physical", position=[-2., 1.25, 0.], orientation=[0., 0., 0., 1.])
    cfg["sensor_config"]["VisionSensor"]["sensor_kwargs"].update(image_height=256, image_width=256)
    return cfg


def camera(eye, look):
    eye, look = torch.tensor(eye, dtype=torch.float32), torch.tensor(look, dtype=torch.float32)
    z = (eye-look) / torch.linalg.norm(eye-look)
    x = torch.linalg.cross(torch.tensor([0., 0., 1.]), z); x /= torch.linalg.norm(x)
    y = torch.linalg.cross(z, x)
    og.sim.viewer_camera.set_position_orientation(eye, T.mat2quat(torch.stack([x, y, z], dim=1)))
    og.sim.viewer_camera.focal_length = 15.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--scene", default="house_double_floor_lower")
    p.add_argument("--bin-model", default="djgllo")
    p.add_argument("--inspect-only", action="store_true")
    p.add_argument('--config',default=str(ROOT/'configs/fetch_dispose_v0.json'))
    p.add_argument('--drop-yaws',type=int,default=1,help='Independent initial orientations per object; asset test only')
    p.add_argument('--categories',nargs='+',help='Validate only these configured categories')
    args = p.parse_args()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=False)
    protocol = read(args.config)
    save(out/'protocol.json',protocol)
    result = {"scene": args.scene, "status": "loading", "robot_task_success": False,
              "scope": "Physics asset diagnostic; initialized drop tests are not grasp/carry/place demonstrations", "checks": []}
    save(out / "result.json", result)
    gm.HEADLESS = True; gm.RENDER_VIEWER_CAMERA = True; gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_TRANSITION_RULES = False
    models = protocol['initial_model_pool']
    if args.categories:
        if not set(args.categories)<=set(models):raise ValueError('Unconfigured asset category')
        models={c:models[c] for c in args.categories}
    objects = [] if args.inspect_only else [dict(type="DatasetObject", name="benchmark_bin", category="trash_can", model=args.bin_model, position=[5.6, 2.5, .45])]
    if not args.inspect_only:
        objects += [dict(type="DatasetObject", name=f"benchmark_{cat}", category=cat, model=model,
                         position=[4.0 + i*.2, 2., 1.2]) for i, (cat, model) in enumerate(models.items())]
    writer = None
    try:
        tick = time.monotonic()
        env = og.Environment(configs=dict(env=dict(action_frequency=30, rendering_frequency=30, physics_frequency=120),
            scene=dict(type="InteractiveTraversableScene", scene_model=args.scene, include_robots=False),
            robots=[robot_config()], objects=objects))
        scene, robot = env.scene, env.robots[0][0]
        hold = torch.zeros(robot.action_dim)
        for name, (group, index) in robot.controllers.items():
            hold[robot.controller_action_idx[name]] = ControllerView.compute_no_op_action(group, index)
        hold[robot.controller_action_idx["base"]] = 0.
        for _ in range(30): env.step(hold.unsqueeze(0))
        result.update(load_seconds=time.monotonic()-tick, action_dim=robot.action_dim,
                      controller_indices={k:v.tolist() for k,v in robot.controller_action_idx.items()},
                      status="loaded", objects=len(scene.objects))
        supports = []
        for obj in scene.objects:
            if obj.category in protocol["support_categories"]:
                lo, hi = obj.aabb
                supports.append(dict(name=obj.name, category=obj.category, aabb=[lo.tolist(), hi.tolist()],
                                     height_in_range=.55 <= float(hi[2]) <= .95))
        save(out / "supports.json", supports)
        grid = scene.trav_map._erode_trav_map(scene.trav_map.floor_map[0].clone(), robot=robot)
        np.savez_compressed(out / "traversability.npz", grid=arr(grid))
        result["traversable_cells"] = int((grid == 255).sum())
        result["supports"] = len(supports)
        result["height_filtered_supports"] = sum(s["height_in_range"] for s in supports)
        save(out / "result.json", result)
        if args.inspect_only:
            result["status"] = "scene_inspection_complete"
            return
        bin_obj = scene.object_registry("name", "benchmark_bin")
        # Move diagnostic objects only during setup / independent asset tests.
        table = scene.object_registry("name", "breakfast_table_xftrki_0")
        if table is None: raise RuntimeError("Development fixture table absent")
        top = float(table.aabb[1][2])
        for i, category in enumerate(models):
            obj = scene.object_registry("name", f"benchmark_{category}")
            xyz = torch.tensor([4.0+i*.14, 1.85, top+.25])
            obj.set_position_orientation(xyz, torch.tensor([0., 0., 0., 1.])); og.sim.step()
            xyz[2] += top-float(obj.aabb[0][2])+.005
            obj.set_position_orientation(xyz, torch.tensor([0., 0., 0., 1.])); obj.keep_still()
        xyz = torch.tensor([5.6, 2.5, .5])
        bin_obj.set_position_orientation(xyz, torch.tensor([0., 0., 0., 1.])); og.sim.step()
        xyz[2] -= float(bin_obj.aabb[0][2])-.003
        bin_obj.set_position_orientation(xyz, torch.tensor([0., 0., 0., 1.])); bin_obj.keep_still()
        for _ in range(90): env.step(hold.unsqueeze(0))
        camera([5.4, 1.8, 1.7], [5.6, 2.5, .2])
        for _ in range(5): og.sim.render()
        Image.fromarray(arr(og.sim.viewer_camera.get_obs()[0]["rgb"])[..., :3]).save(out/"initial.png")
        scene.save(str(out/"development_scene.json"))
        initial_state = copy.deepcopy(og.sim.dump_state())
        volumes=[link for link in bin_obj.links.values() if link.is_meta_link and
                 link.meta_link_type in ('fillable','openfillable')]
        if not volumes:raise RuntimeError('Bin has no native fillable volume')
        result['bin_fillable_volumes']=[dict(name=x.name,aabb=[v.tolist() for v in x.aabb]) for x in volumes]
        def geometry_inside(obj):
            points=[link.visual_boundary_points_world for link in obj.links.values() if not link.is_meta_link]
            points=[x for x in points if x is not None and len(x)]
            if not points:return False
            points=torch.cat(points);inside=torch.zeros(len(points),dtype=torch.bool)
            for volume in volumes:inside |= volume.check_points_in_volume(points)
            return bool(inside.all())
        writer = imageio.get_writer(out/"container_physics_qa.mp4", fps=10, codec="libx264")
        for category,trial in itertools.product(models,range(args.drop_yaws)):
            og.sim.load_state(copy.deepcopy(initial_state))
            for _ in range(5): env.step(hold.unsqueeze(0))
            obj = scene.object_registry("name", f"benchmark_{category}")
            previous_pose = obj.get_position_orientation()
            bin_lo, bin_hi = bin_obj.aabb
            xyz = (bin_lo+bin_hi)/2
            xyz[2] = bin_hi[2]+obj.aabb_extent[2]/2+.06
            initial_bin_pose = [v.tolist() for v in bin_obj.get_position_orientation()]
            angle=2*math.pi*trial/args.drop_yaws
            obj.set_position_orientation(xyz,T.euler2quat(torch.tensor([0.,0.,angle]))); obj.keep_still()
            rows = []
            for step in range(120):
                env.step(hold.unsqueeze(0))
                inside = bool(obj.states[Inside].get_value(bin_obj)) if Inside in obj.states else None
                rows.append({"step":step, "position":obj.get_position_orientation()[0].tolist(), "inside":inside,
                             "geometry_inside":bool(inside) and geometry_inside(obj),
                             "velocity": obj.get_linear_velocity().tolist()})
                if step%3 == 0:
                    frame = Image.fromarray(arr(og.sim.viewer_camera.get_obs()[0]["rgb"])[..., :3])
                    draw = ImageDraw.Draw(frame); draw.rectangle([0,0,frame.width,48], fill="black")
                    draw.text((8,8), f"ASSET DROP QA ONLY | {category} | yaw={trial} | full_inside={rows[-1]['geometry_inside']}", fill="white")
                    writer.append_data(np.asarray(frame))
            positions = np.array([r["position"] for r in rows[-30:]])
            row = {"category":category, "model":models[category], "trial":trial,
                   "inside_final_second":all(r["inside"] for r in rows[-30:]),
                   "geometry_inside_final_second":all(r['geometry_inside'] for r in rows[-30:]),
                   "full_entry_observed":any(r['geometry_inside'] for r in rows),
                   "full_entry_frames":sum(r['geometry_inside'] for r in rows),
                   "stable_spread_m":float(np.linalg.norm(positions-positions.mean(0), axis=1).max()),
                   "final_position":rows[-1]["position"], "bin_aabb":[bin_lo.tolist(),bin_hi.tolist()],
                   "initial_bin_pose":initial_bin_pose,
                   "final_bin_pose":[v.tolist() for v in bin_obj.get_position_orientation()],
                   "not_robot_placement":True}
            result["checks"].append(row)
            suffix='' if args.drop_yaws==1 else f'_{trial}'
            save(out/f"drop_{category}{suffix}.json", rows)
            save(out/"result.json", result)
            print("CONTAINER_CHECK", json.dumps(row), flush=True)
        result["status"] = "container_qa_complete"
        result["all_drop_checks_passed"] = all(r["inside_final_second"] and r['geometry_inside_final_second']
                                              and r["stable_spread_m"] < .01 for r in result["checks"])
        result['all_entry_checks_passed']=all(r['full_entry_observed'] for r in result['checks'])
        result['entry_criterion']='Native Inside and full geometry containment on the same simulated frame, matching target_inside; no dwell gate.'
        result['settled_criterion']='Additional diagnostic: containment and near-stationarity in the final second, not the benchmark success gate.'
    except Exception:
        result["status"] = "error"; result["error"] = traceback.format_exc()
        traceback.print_exc()
        raise
    finally:
        if writer: writer.close()
        save(out / "result.json", result)
        try:og.shutdown()
        except SystemExit:pass


if __name__ == "__main__":
    main()
