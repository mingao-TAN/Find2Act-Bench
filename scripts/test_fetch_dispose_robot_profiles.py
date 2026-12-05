"""CPU tests of embodiment interfaces; no simulator, driver or policy is loaded."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from fetch_dispose_robot_profiles import (bind_cameras, gripper_group_for_arm,
    gripper_is_closed, load_robot_profile, native_action_spec, proprioception_spec,
    validate_native_action, validate_native_robot)


class FakeControllerView:
    @staticmethod
    def get_controller_type_str(group):return group

    @staticmethod
    def get_command_input_limits(group):
        return (np.array([-1.]), np.array([1.])) if group=='MultiFingerGripperController' else None


def fake_robot(profile, arm_dof=7):
    groups={};sizes={};config=profile.robot_config()
    for name in profile.proprio_groups:
        if name=='base_qvel':size=3
        elif name.startswith('dd_base_'):size=1
        elif name.startswith('arm_'):size=arm_dof
        elif name.startswith('eef_'):size=3 if name.endswith('_pos') else 4
        elif name.startswith('gripper_'):size=2
        elif name.startswith('trunk_'):size=4 if profile.model=='r1pro' else 1
        elif name.startswith('camera_'):size=2
        else:raise AssertionError(name)
        # Distinct values catch accidentally reordered groups of the same length.
        groups[name]=np.full(size, len(groups)+1, np.float32)
    for name in config['controller_config']:
        if name=='base':sizes[name]=3 if profile.model=='r1pro' else 2
        elif name=='trunk':sizes[name]=4 if profile.model=='r1pro' else 1
        elif name=='camera':sizes[name]=0 if profile.model=='r1pro' else 2
        elif name.startswith('arm_'):sizes[name]=arm_dof
        else:sizes[name]=1
    # Dictionary order is irrelevant; indices describe the actual native vector.
    indices={};offset=0
    for name,size in sizes.items():
        indices[name]=np.arange(offset,offset+size,dtype=np.int64);offset+=size
    robot=SimpleNamespace(model=profile.model,is_locomotion=True,is_manipulation=True,
        grasping_mode='physical',arm_names=list(profile.arm_names),action_dim=offset,
        controller_action_idx=indices,controllers={name:(values['name'],0)
            for name,values in config['controller_config'].items()},
        _get_proprioception_dict=lambda:groups,
        get_proprioception=lambda:(np.concatenate([groups[k] for k in profile.proprio_groups]),{}))
    return robot


class RobotProfileTests(unittest.TestCase):
    def test_reference_profile_keeps_exact_r1pro_contract(self):
        profile=load_robot_profile()
        self.assertEqual((profile.profile_id,profile.id,profile.model),('r1pro','r1pro','r1pro'))
        self.assertEqual((profile.expected_action_dim,profile.expected_proprio_dim),(23,61))
        self.assertEqual(profile.initialization,'stored_recipe')
        self.assertEqual(profile.arm_names,('left','right'))
        self.assertEqual(set(profile.camera_tokens),{'head','left_wrist','right_wrist'})
        config=profile.robot_config()
        self.assertEqual(len(config['reset_joint_pos']),28)
        self.assertEqual(config['controller_config']['base']['name'],'HolonomicBaseJointController')
        self.assertFalse(config['action_normalize']);self.assertEqual(config['grasping_mode'],'physical')

    def test_profiles_round_trip_as_embedded_json_and_paths(self):
        for name in ('r1pro','fetch'):
            profile=load_robot_profile(name)
            embedded=json.loads(json.dumps(profile.to_dict()))
            self.assertEqual(load_robot_profile(embedded),profile)
            self.assertIs(load_robot_profile(profile),profile)
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'profile.json';path.write_text(json.dumps(embedded))
                self.assertEqual(load_robot_profile(path),profile)
            config=profile.robot_config();config['model']='changed'
            self.assertEqual(profile.robot_config()['model'],name)

    def test_fetch_uses_model_initialization_and_its_actual_sensors(self):
        profile=load_robot_profile('fetch')
        self.assertEqual(profile.initialization,'model_default')
        self.assertNotIn('reset_joint_pos',profile.robot_config())
        self.assertEqual(profile.robot_config()['default_reset_mode'],'tuck')
        self.assertEqual(profile.arm_names,('0',))
        self.assertEqual(profile.robot_config()['controller_config']['base']['name'],'DifferentialDriveController')
        cameras={name:SimpleNamespace(modalities={'rgb','depth_linear','seg_instance'})
                 for name in ('robot_fetch:eyes:Camera:0','robot_fetch:eef_link:Camera:0')}
        bound=bind_cameras(cameras,profile)
        self.assertEqual(set(bound),{'head','wrist_0'})
        self.assertIs(bound['head'],cameras['robot_fetch:eyes:Camera:0'])
        self.assertNotIn('left_wrist',bound)

    def test_dynamic_single_and_dual_arm_action_and_proprio_dimensions(self):
        for name,dimension,proprio in [('r1pro',23,61),('fetch',13,33)]:
            profile=load_robot_profile(name);robot=fake_robot(profile)
            spec=native_action_spec(profile,robot,np.zeros(dimension),FakeControllerView)
            self.assertEqual(spec['dimension'],dimension)
            self.assertEqual(spec['embodiment_id'],name)
            self.assertEqual(spec['indices']['base'],robot.controller_action_idx['base'].tolist())
            self.assertEqual(len(spec['indices']['base']),3 if name=='r1pro' else 2)
            observed=proprioception_spec(profile,robot)
            self.assertEqual(observed['dimension'],proprio)
            self.assertEqual(observed['groups'][-1]['stop'],proprio)
            self.assertEqual(observed['group_names'],list(profile.proprio_groups))
        profile=load_robot_profile('fetch');robot=fake_robot(profile,arm_dof=6)
        self.assertEqual(native_action_spec(profile,robot,np.zeros(12),FakeControllerView)['dimension'],12)
        self.assertEqual(proprioception_spec(profile,robot)['dimension'],31)

    def test_close_direction_and_hysteresis_are_command_diagnostics(self):
        profile=load_robot_profile('fetch')
        self.assertTrue(gripper_is_closed(profile,'gripper_0',-.7))
        self.assertFalse(gripper_is_closed(profile,'gripper_0',.7))
        self.assertIsNone(gripper_is_closed(profile,'gripper_0',0.))
        config=profile.to_dict();config['grippers']['gripper_0'].update(
            close_direction='upper',close_threshold=.5,open_threshold=-.5)
        upper=load_robot_profile(config)
        self.assertTrue(gripper_is_closed(upper,'gripper_0',.7))
        self.assertFalse(gripper_is_closed(upper,'gripper_0',-.7))
        self.assertIsNone(gripper_is_closed(upper,'gripper_0',0.))
        with self.assertRaises(ValueError):gripper_is_closed(profile,'gripper_left',0.)

    def test_invalid_profile_fields_capabilities_and_groups_are_rejected(self):
        base=load_robot_profile('fetch').to_dict()
        changes=[{'schema_version':2},{'primary_camera':'missing'},
                 {'proprio_groups':['target_position']},{'proprio_groups':['eef_left_pos']},
                 {'proprio_groups':['robot_pos']},{'arm_names':['0','0']},
                 {'initialization':'reuse_r1pro_qpos'},{'expected_action_dim':True},
                 {'camera_tokens':{'head':''}},{'unknown_profile_option':True}]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):
                load_robot_profile(dict(base,**change))
        for field,value in [('grasping_mode','assisted'),('fixed_base',True),('action_normalize','false')]:
            row=deepcopy(base);row['robot_config'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):load_robot_profile(row)
        for group in ('base','arm_0','gripper_0'):
            row=deepcopy(base);del row['robot_config']['controller_config'][group]
            with self.subTest(group=group),self.assertRaises(ValueError):load_robot_profile(row)
        row=deepcopy(base);row['robot_config']['controller_config']['gripper_0']['name']='JointController'
        with self.assertRaisesRegex(ValueError,'grasp adapter'):load_robot_profile(row)

    def test_camera_binding_rejects_missing_ambiguous_duplicate_or_wrong_modality(self):
        profile=load_robot_profile('fetch')
        sensor=SimpleNamespace(modalities={'rgb','depth_linear'})
        valid={'eyes:Camera:0':sensor,'eef_link:Camera:0':sensor}
        with self.assertRaises(ValueError):bind_cameras({},profile)
        with self.assertRaises(ValueError):bind_cameras(dict(valid,another_eyes=sensor),profile)
        row=profile.to_dict();row['camera_tokens']['wrist_0']='eyes'
        with self.assertRaises(ValueError):bind_cameras(valid,load_robot_profile(row))
        invalid=dict(valid);invalid['eyes:Camera:0']=SimpleNamespace(modalities={'rgb'})
        with self.assertRaises(ValueError):bind_cameras(invalid,profile)

    def test_action_validation_never_pads_truncates_or_clips(self):
        original=np.array([2.,-3.,.25],np.float64)
        result=validate_native_action(original,3)
        self.assertEqual(result.dtype,np.float32);np.testing.assert_array_equal(result,original)
        for value in ([1,2],[[1,2,3]],[1,np.nan,3],[1,np.inf,3],[1,1e100,3],
                      ['1','2','3'],[1+1j,2,3],[True,False,True]):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_native_action(value,3)
        np.testing.assert_array_equal(original,[2.,-3.,.25])

    def test_native_capability_or_index_mismatch_is_an_error(self):
        profile=load_robot_profile('fetch');robot=fake_robot(profile)
        for field,value in [('model','wrong'),('is_locomotion',False),('is_manipulation',False),
                            ('grasping_mode','sticky'),('arm_names',['left'])]:
            wrong=deepcopy(robot);setattr(wrong,field,value)
            with self.subTest(field=field),self.assertRaises(ValueError):validate_native_robot(profile,wrong)
        robot.controller_action_idx['arm_0'][0]=0
        with self.assertRaises(ValueError):native_action_spec(profile,robot,np.zeros(13),FakeControllerView)
        robot=fake_robot(profile);robot.controller_action_idx['gripper_0']=np.array([11,12])
        with self.assertRaises(ValueError):gripper_group_for_arm(profile,'0',robot.controller_action_idx)
        with self.assertRaises(ValueError):gripper_group_for_arm(profile,'left',robot.controller_action_idx)

    def test_actual_proprio_groups_and_order_must_match(self):
        profile=load_robot_profile('fetch');robot=fake_robot(profile)
        values=robot.get_proprioception()[0]
        robot.get_proprioception=lambda:(values[::-1],{})
        with self.assertRaisesRegex(ValueError,'order'):proprioception_spec(profile,robot)
        robot=fake_robot(profile);available=robot._get_proprioception_dict();available.pop('eef_0_pos')
        with self.assertRaisesRegex(ValueError,'lacks'):proprioception_spec(profile,robot)

    def test_native_gripper_type_and_reference_dimensions_are_checked(self):
        profile=load_robot_profile('fetch');robot=fake_robot(profile)
        robot.controllers['gripper_0']=('JointController',0)
        with self.assertRaisesRegex(ValueError,'unsupported'):
            native_action_spec(profile,robot,np.zeros(13),FakeControllerView)
        profile=load_robot_profile('r1pro');robot=fake_robot(profile,arm_dof=6)
        with self.assertRaisesRegex(ValueError,'dimension changed'):
            native_action_spec(profile,robot,np.zeros(robot.action_dim),FakeControllerView)
        with self.assertRaisesRegex(ValueError,'dimension changed'):proprioception_spec(profile,robot)


if __name__=='__main__':
    result=unittest.main(exit=False)
    if 'omnigibson' in sys.modules:raise AssertionError('CPU tests imported the simulator')
    raise SystemExit(not result.result.wasSuccessful())
