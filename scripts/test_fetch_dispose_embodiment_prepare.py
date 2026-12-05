"""CPU checks for independent robot initialization on shared world recipes."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from fetch_dispose_catalog import read, save
from prepare_fetch_dispose import (
    completed_scene_report, floor_height_from_hits, initialize_robot_for_recipe,
    preparation_protocol, prepared_episode_metadata, save_preparation_protocol,
    validate_recipe_robot_binding,
)


class FakeRobot:
    def __init__(self):
        self.events=[]
        self.position=[110.,110.,1.]
        self.orientation=[0.,0.,0.,1.]
        self.q=[]
        self.root_link=SimpleNamespace(get_position_orientation=lambda:
            ([110.,110.,1.],[0.,0.,0.,1.]))

    def set_position_orientation(self, position, orientation):
        self.events.append(('pose',copy.deepcopy(position),copy.deepcopy(orientation)))
        self.position=list(position);self.orientation=list(orientation)

    def set_joint_positions(self, positions):
        self.events.append(('qpos',list(positions)));self.q=list(positions)

    def set_joint_velocities(self, velocities):
        self.events.append(('qvel',list(velocities)))

    def keep_still(self):self.events.append(('still',))
    def get_position_orientation(self):return self.position,self.orientation
    def get_joint_positions(self):return self.q


def profile(mode, name='custom-single-arm'):
    return SimpleNamespace(initialization=mode,profile_id=name,model='fetch',
                           to_dict=lambda:dict(profile_id=name,model='fetch',initialization=mode))


class EmbodimentPreparationTests(unittest.TestCase):
    def setUp(self):
        yaw=.7
        self.row=dict(episode_id='room__apple__101',scene='room',category='apple',
                      robot_pose=[[1.25,-2.5,.013],[.001,-.002,math.sin(yaw/2),math.cos(yaw/2)]],
                      robot_root_pose=[[-2.,1.25,0.],[0.,0.,0.,1.]],
                      robot_qpos=[100.+i for i in range(28)],
                      search_geodesic_m=7.1,transport_geodesic_m=4.2,
                      target_pose=[[4.,5.,.8],[0.,0.,0.,1.]],
                      bin_pose=[[7.,8.,.2],[0.,0.,0.,1.]])

    def test_native_body_receives_its_own_joints_before_shared_start_pose(self):
        robot=FakeRobot();before=copy.deepcopy(self.row);own_joints=[.1*i for i in range(14)]
        details=initialize_robot_for_recipe(robot,self.row,profile('model_default'),
            own_joints,.12,.02,list,lambda:robot.events.append(('world',)))
        kinds=[event[0] for event in robot.events]
        self.assertEqual(kinds,['world','qpos','qvel','pose','still'])
        self.assertEqual(robot.q,own_joints)
        self.assertEqual(robot.position[:2],self.row['robot_pose'][0][:2])
        self.assertAlmostEqual(robot.position[2],.145)
        self.assertEqual(robot.orientation[:2],[0.,0.])
        self.assertAlmostEqual(sum(v*v for v in robot.orientation),1.)
        self.assertFalse(details['xy_yaw_relocated'])
        self.assertEqual(self.row,before)

    def test_reference_body_preserves_stored_pose_then_world_then_stored_joints(self):
        robot=FakeRobot()
        details=initialize_robot_for_recipe(robot,self.row,profile('stored_recipe','r1pro'),
            None,None,None,list,lambda:robot.events.append(('world',)))
        self.assertEqual([e[0] for e in robot.events],['pose','still','world','qpos','qvel'])
        self.assertEqual(robot.position,self.row['robot_pose'][0])
        self.assertEqual(robot.orientation,self.row['robot_pose'][1])
        self.assertEqual(robot.q,self.row['robot_qpos'])
        self.assertEqual(details,{'source':'stored_recipe'})

    def test_per_body_metadata_keeps_world_layout_and_replaces_reference_joint_state(self):
        robot=FakeRobot();own_joints=[.01]*14
        p=profile('model_default')
        details=initialize_robot_for_recipe(robot,self.row,p,own_joints,.12,0.,list)
        saved=prepared_episode_metadata(self.row,robot,p,details)
        self.assertEqual(saved['episode_id'],self.row['episode_id'])
        for key in ['target_pose','bin_pose']:
            self.assertEqual(saved[key],self.row[key])
        self.assertEqual(saved['reference_start_pose'],self.row['robot_pose'])
        self.assertEqual(saved['robot_qpos'],own_joints)
        self.assertEqual(saved['robot_root_pose'][0],[110.,110.,1.])
        self.assertEqual(saved['embodiment_id'],p.profile_id)
        self.assertEqual(saved['robot_profile'],p.to_dict())
        self.assertIsNone(saved['search_geodesic_m'])
        self.assertIsNone(saved['transport_geodesic_m'])
        self.assertEqual(saved['reference_geodesics'],
                         {'embodiment':'r1pro','search_m':7.1,'transport_m':4.2})

    def test_reference_metadata_retains_exact_recipe_pose_and_joint_values(self):
        result=prepared_episode_metadata(self.row,FakeRobot(),profile('stored_recipe'),
                                         {'source':'stored_recipe'})
        for key in ['robot_pose','robot_qpos','robot_root_pose']:
            self.assertEqual(result[key],self.row[key])

    def test_ground_height_uses_only_upward_floor_surfaces(self):
        hits=[dict(hit=True,rigidBody='/World/chair/base',position=[0,0,.6],normal=[0,0,1]),
              dict(hit=True,rigidBody='/World/floor/base',position=[0,0,-.04],normal=[0,0,-1]),
              dict(hit=True,rigidBody='/World/floor/base',position=[0,0,.01],normal=[0,0,1]),
              dict(hit=True,rigidBody='/World/floor-other/base',position=[0,0,.8],normal=[0,0,1])]
        self.assertEqual(floor_height_from_hits(hits,['/World/floor']),.01)
        with self.assertRaisesRegex(ValueError,'no supporting floor'):
            floor_height_from_hits(hits,[])

    def test_protocol_binding_does_not_mutate_shared_world_definition(self):
        original={'robot':'r1pro','constraints':{'lift_m':.1},'categories':{'apple':'apple'}}
        before=copy.deepcopy(original)
        adapted=preparation_protocol(original,profile('model_default'))
        self.assertEqual(original,before)
        self.assertEqual(adapted['robot'],'fetch')
        self.assertEqual(adapted['embodiment_id'],'custom-single-arm')
        self.assertEqual(adapted['constraints'],original['constraints'])

    def test_stored_recipe_cannot_assign_reference_joints_to_a_different_model(self):
        with self.assertRaisesRegex(ValueError,'different robot model'):
            validate_recipe_robot_binding({'robot':'r1pro'},profile('stored_recipe'))
        validate_recipe_robot_binding({'robot':'fetch'},profile('stored_recipe'))
        validate_recipe_robot_binding({'robot':'r1pro'},profile('model_default'))

    def test_reused_native_metadata_retains_original_distance_provenance(self):
        row=copy.deepcopy(self.row)
        row['reference_geodesics']={'embodiment':'original-body','search_m':8.,'transport_m':3.}
        row['search_geodesic_m']=row['transport_geodesic_m']=None
        p=profile('model_default');robot=FakeRobot()
        result=prepared_episode_metadata(row,robot,p,{})
        self.assertEqual(result['reference_geodesics'],row['reference_geodesics'])

    def test_resume_never_rebinds_an_existing_task_directory_to_another_body(self):
        # Real profile parsing checks persisted identity, including legacy R1Pro roots.
        from fetch_dispose_robot_profiles import load_robot_profile
        r1=load_robot_profile('r1pro');fetch=load_robot_profile('fetch')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            save(path/'protocol.json',{'robot':'r1pro'})
            save_preparation_protocol(path,preparation_protocol({'robot':'r1pro'},r1))
            before=(path/'protocol.json').read_bytes()
            with self.assertRaisesRegex(ValueError,'separate task directory'):
                save_preparation_protocol(path,preparation_protocol({'robot':'r1pro'},fetch))
            self.assertEqual((path/'protocol.json').read_bytes(),before)

    def test_resume_does_not_reuse_other_embodiments_finished_scene_results(self):
        from fetch_dispose_robot_profiles import load_robot_profile
        fetch=load_robot_profile('fetch')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'room';path.mkdir()
            row={'episode_id':'room__apple__101','scene':'room'}
            save(path/'summary.json',dict(status='passed',total=1,passed=1,failed=0,
                episodes=[dict(episode_id=row['episode_id'],passed=True)],embodiment_id=fetch.profile_id))
            save(path/row['episode_id']/'result.json',dict(episode_id=row['episode_id'],
                status='finished',load_test_passed=True))
            self.assertIsNotNone(completed_scene_report(folder,'room',[row],embodiment_id=fetch.profile_id))
            self.assertIsNone(completed_scene_report(folder,'room',[row],embodiment_id='different-profile'))


if __name__=='__main__':unittest.main()
