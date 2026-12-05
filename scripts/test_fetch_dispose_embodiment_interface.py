"""CPU integration checks across observation, policy and per-embodiment scoring."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fetch_dispose_catalog import ROOT, read, save
from fetch_dispose_example_policy import HoldPolicy
from fetch_dispose_robot_profiles import load_robot_profile
from fetch_dispose_tracks import protocol_for_track
from run_fetch_dispose import validate_observation, run_episode
from score_fetch_dispose import summarize


def observation(profile='fetch', dimension=27, action_dimension=13):
    robot=load_robot_profile(profile)
    calibration=dict(K=np.eye(3),rotation=np.eye(3),position=np.zeros(3))
    return dict(rgb={'head':np.zeros((120,160,3),np.uint8)},
        head_depth=np.ones((120,160),np.float32),proprio=np.arange(dimension,dtype=np.float32),
        relative_odometry=np.zeros(3),head_camera=calibration,
        camera_calibration={'head':calibration},time_s=0.,
        embodiment=dict(embodiment_id=robot.profile_id,robot_model=robot.model,
            cameras={'head':[120,160,3]},primary_camera='head',
            proprio={'dimension':dimension},action_dimension=action_dimension))


class EmbodimentInterfaceTests(unittest.TestCase):
    def test_native_single_camera_observation_and_variable_action_policy(self):
        obs=observation()
        spec=dict(dimension=13,hold_action=np.linspace(-.2,.2,13),
                  embodiment_id=load_robot_profile('fetch').profile_id)
        validate_observation(obs,spec)
        policy=HoldPolicy({})
        policy.reset(obs,spec)
        decision=policy.act(obs)
        np.testing.assert_array_equal(decision['action'],spec['hold_action'].astype(np.float32))
        self.assertEqual(set(obs['rgb']),{'head'})
        self.assertEqual(decision['action'].shape,(13,))

    def test_r1pro_vector_cannot_masquerade_as_another_native_state(self):
        obs=observation()
        obs['proprio']=np.zeros(61)
        with self.assertRaisesRegex(ValueError,'proprio'):
            validate_observation(obs)

    def test_observation_and_controller_body_must_agree(self):
        obs=observation()
        with self.assertRaisesRegex(ValueError,'embodiments differ'):
            validate_observation(obs,dict(dimension=23,embodiment_id='r1pro'))

    def test_every_real_camera_requires_its_calibration(self):
        obs=observation();obs['rgb']['wrist']=np.zeros((120,160,3),np.uint8)
        obs['embodiment']['cameras']['wrist']=[120,160,3]
        with self.assertRaisesRegex(ValueError,'calibration'):
            validate_observation(obs)

    def fixtures(self, profile='r1pro'):
        robot=load_robot_profile(profile)
        protocol=protocol_for_track(read(ROOT/'configs/benchmark.json'),'V1')
        protocol['robot_profile']=robot.to_dict()
        tasks=[dict(episode_id='one',scene='office_bike',category='tennis_ball'),
               dict(episode_id='two',scene='office_bike',category='tennis_ball')]
        result=dict(episode_id='one',mode='policy',status='finished',success=False,
            benchmark=protocol['benchmark'],protocol_version=protocol['protocol_version'],
            timing_mode='wall_clock',wall_time_limit_s=600.,
            embodiment_id=robot.profile_id,robot_model=robot.model)
        return dict(protocol=protocol,episodes=tasks),result

    def test_complete_denominator_is_preserved_per_body(self):
        recipes,result=self.fixtures('fetch')
        report=summarize(recipes,[result])
        self.assertEqual(report['embodiment_id'],load_robot_profile('fetch').profile_id)
        self.assertEqual(report['overall']['episodes'],2)
        self.assertEqual(report['overall']['submitted'],1)
        self.assertEqual(report['overall']['missing'],1)

    def test_mixed_robot_submissions_are_rejected(self):
        recipes,first=self.fixtures('fetch')
        second=copy.deepcopy(first);second.update(episode_id='two',
            embodiment_id=load_robot_profile('r1pro').profile_id,robot_model='r1pro')
        with self.assertRaisesRegex(ValueError,'embodiment'):
            summarize(recipes,[first,second])

    def test_historical_r1pro_records_stay_readable(self):
        recipes,result=self.fixtures('r1pro')
        result.pop('embodiment_id');result.pop('robot_model')
        self.assertEqual(summarize(recipes,[result])['overall']['submitted'],1)

    def test_other_bodies_must_declare_their_identity(self):
        recipes,result=self.fixtures('fetch')
        result.pop('embodiment_id');result.pop('robot_model')
        with self.assertRaisesRegex(ValueError,'embodiment'):
            summarize(recipes,[result])

    def test_early_runtime_failure_keeps_the_selected_body_in_scoring(self):
        recipes,_=self.fixtures('fetch')
        args=SimpleNamespace(smoke=False,policy='agent:Policy',track='V1',max_wall_seconds=None)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);episode=root/'task';episode.mkdir()
            save(episode/'episode.json',dict(episode_id='one',
                robot_profile=load_robot_profile('fetch').to_dict()))
            save(root/'protocol.json',recipes['protocol'])
            with patch('run_fetch_dispose.version',side_effect=RuntimeError('test runtime unavailable')), \
                    patch('run_fetch_dispose.traceback.print_exc'):
                _,result=run_episode(args,episode,root/'result')
            self.assertEqual(result['status'],'error')
            self.assertEqual(result['embodiment_id'],load_robot_profile('fetch').profile_id)
            self.assertEqual(summarize(recipes,[result])['overall']['errors'],1)


if __name__=='__main__':
    unittest.main()
