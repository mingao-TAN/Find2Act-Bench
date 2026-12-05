"""CPU regression checks for the portable public package; no simulator is imported."""
import ast
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fetch_dispose_catalog import ROOT, read, save
from fetch_dispose_tracks import protocol_for_track
from run_fetch_dispose import default_task_root
from run_fetch_dispose_initial_baseline import summarize as baseline_summary
from score_fetch_dispose import summarize
from r1pro_carry_kinematics import r1pro_urdf_path


class ReleaseTests(unittest.TestCase):
    def case(self):
        protocol=protocol_for_track(read(ROOT/'configs/benchmark.json'),'V1')
        tasks=[dict(episode_id=f's__cola_bottle__{seed}',scene='s',category='cola_bottle')
               for seed in (101,202)]
        protocol['test_scene_candidates']=['s'];protocol['categories']={'cola_bottle':'cola bottle'}
        row=dict(episode_id=tasks[0]['episode_id'],mode='policy',status='finished',success=False,
                 benchmark=protocol['benchmark'],protocol_version=protocol['protocol_version'],
                 timing_mode='wall_clock',wall_time_limit_s=600.,wall_time_s=10.,sim_time_s=1.)
        return dict(protocol=protocol,episodes=tasks),row

    def test_interruption_is_separate_without_changing_fixed_denominator(self):
        recipes,row=self.case()
        interrupted=dict(row,episode_id=recipes['episodes'][1]['episode_id'],status='interrupted')
        overall=summarize(recipes,[row,interrupted])['overall']
        self.assertEqual(overall['episodes'],2)
        self.assertEqual(overall['submitted'],1)
        self.assertEqual(overall['missing'],1)
        self.assertEqual(overall['excluded_interrupted'],1)
        self.assertEqual(overall['success_rate'],0.)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            summarize(recipes,[interrupted,interrupted])
        with self.assertRaisesRegex(ValueError,'Interrupted success'):
            summarize(recipes,[dict(interrupted,success=True)])

    def test_unfinished_and_privileged_records_are_not_valid_submissions(self):
        recipes,row=self.case()
        for status in ('loading','running','initializing_policy'):
            with self.subTest(status=status),self.assertRaisesRegex(ValueError,'Nonterminal'):
                summarize(recipes,[dict(row,status=status)])
        with self.assertRaises(ValueError):
            summarize(recipes,[dict(row,mode='known_goal_demonstration')])

    def test_baseline_progress_excludes_interruption_and_preserves_raw_record(self):
        recipes,row=self.case()
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);save(out/'protocol.json',recipes['protocol'])
            save(out/'results/s'/row['episode_id']/'result.json',row)
            interrupted=dict(row,episode_id=recipes['episodes'][1]['episode_id'],status='interrupted')
            path=out/'results/s'/interrupted['episode_id']/'result.json';save(path,interrupted)
            original=path.read_bytes()
            report=baseline_summary(out,dict(baseline_episode_ids=[r['episode_id'] for r in recipes['episodes']]))
            self.assertEqual((report['attempted'],report['completed'],report['interrupted']),(2,1,1))
            self.assertEqual((report['failures'],report['remaining']),(1,1))
            self.assertIsNone(report['final_score']);self.assertIsNone(report['success_rate_100'])
            self.assertEqual(path.read_bytes(),original)

    def test_public_task_grid_and_official_demo_recipes(self):
        recipes=read(ROOT/'episodes.json');protocol=recipes['protocol']
        ids={r['episode_id'] for r in recipes['episodes']}
        expected={f'{s}__{c}__{k}' for s in protocol['test_scene_candidates']
                  for c in protocol['categories'] for k in protocol['layout_seeds']}
        self.assertEqual(len(recipes['episodes']),600);self.assertEqual(ids,expected)
        self.assertEqual((len(protocol['test_scene_candidates']),len(protocol['categories'])),(20,10))
        for path in (ROOT/'optional/known_goal_demo/navigation_recipe.json',
                     ROOT/'configs/find2act_known_office_bike_tennis202.json',
                     ROOT/'configs/find2act_known_office_bike_tennis202_opposite_bin.json'):
            self.assertEqual(read(path)['episode_id'],'office_bike__tennis_ball__202')
            self.assertIn(read(path)['episode_id'],ids)

    def test_external_asset_and_default_task_paths(self):
        self.assertEqual(default_task_root(),ROOT/'local/tasks')
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory);urdf=data/'omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf'
            urdf.parent.mkdir(parents=True);urdf.write_text('<robot name="cpu-fixture"/>')
            with patch.dict(os.environ,{'B1K_DATA_PATH':str(data)}):
                self.assertEqual(r1pro_urdf_path(),urdf)

    def test_all_benchmark_local_imports_and_runtime_adapters_are_bundled(self):
        scripts=ROOT/'scripts';installed={p.stem for p in scripts.glob('*.py')}
        for path in scripts.glob('*.py'):
            source=path.read_text();tree=ast.parse(source)
            self.assertNotIn('/'+'home'+'/',source,path.name)
            for node in ast.walk(tree):
                names=([node.module.split('.')[0]] if isinstance(node,ast.ImportFrom) and node.module
                       else [n.name.split('.')[0] for n in node.names] if isinstance(node,ast.Import) else [])
                for name in names:
                    if name.startswith(('fetch_dispose','run_fetch_dispose','prepare_fetch_dispose',
                                        'score_fetch_dispose','export_fetch_dispose','r1pro_',
                                        'demo_vlm','table_cola')):
                        self.assertIn(name,installed,(path.name,name))
        for name in ('pi05_prompt_python.sh','pi05_static_prompt_adapter.py','serve_policy.sh'):
            self.assertTrue((scripts/name).is_file())


if __name__=='__main__':unittest.main()
