"""Native OmniGibson robot profiles, independent of any policy checkpoint.

Importing this module needs only NumPy. OmniGibson is imported lazily by
``native_action_spec`` when its actual ControllerView is needed. Profiles are
configuration for installed robot models, not robot assets or action retargeters.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import numpy as np


PROFILE_ROOT = Path(__file__).resolve().parents[1]/'configs/robots'
_IDENTIFIER = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]*$')
_BASE_PROPRIO = {
    'joint_qpos', 'joint_qpos_sin', 'joint_qpos_cos', 'joint_qvel', 'joint_qeffort',
    'robot_lin_vel', 'robot_ang_vel', 'base_qpos', 'base_qpos_sin', 'base_qpos_cos',
    'base_qvel', 'dd_base_lin_vel', 'dd_base_ang_vel', 'trunk_qpos', 'trunk_qvel',
    'camera_qpos', 'camera_qpos_sin', 'camera_qpos_cos', 'camera_qvel',
}


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _names(values, field):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f'{field} must be a nonempty list')
    if any(not isinstance(v, str) or not _IDENTIFIER.fullmatch(v) for v in values):
        raise ValueError(f'Invalid {field}')
    if len(set(values)) != len(values):
        raise ValueError(f'Duplicate {field}')
    return tuple(values)


@dataclass(frozen=True)
class RobotProfile:
    profile_id: str
    model: str
    camera_tokens: dict
    primary_camera: str
    proprio_groups: tuple
    arm_names: tuple
    initialization: str
    expected_action_dim: int | None
    expected_proprio_dim: int | None
    grippers: dict
    _robot_config: dict

    @property
    def id(self):
        return self.profile_id

    def robot_config(self):
        """Return a fresh native config; no model loading or pose writes occur."""
        config = deepcopy(self._robot_config)
        config['model'] = self.model
        config['proprio_obs'] = list(self.proprio_groups)
        return config

    def to_dict(self):
        return dict(schema_version=1, profile_id=self.profile_id, model=self.model,
                    camera_tokens=deepcopy(self.camera_tokens), primary_camera=self.primary_camera,
                    proprio_groups=list(self.proprio_groups), arm_names=list(self.arm_names),
                    initialization=self.initialization, expected_action_dim=self.expected_action_dim,
                    expected_proprio_dim=self.expected_proprio_dim, grippers=deepcopy(self.grippers),
                    robot_config=self.robot_config())


def load_robot_profile(value='r1pro'):
    """Load a built-in name, JSON path, embedded mapping, or existing profile."""
    if isinstance(value, RobotProfile):
        return value
    if value is None:
        value = 'r1pro'
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if isinstance(value, str) and _IDENTIFIER.fullmatch(value) and not path.is_file():
            path = PROFILE_ROOT/(value+'.json')
        with path.open() as stream:
            value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError('Robot profile must be a name, path or mapping')
    value = deepcopy(value)
    allowed = {'schema_version', 'profile_id', 'model', 'camera_tokens', 'primary_camera',
               'proprio_groups', 'arm_names', 'initialization', 'expected_action_dim',
               'expected_proprio_dim', 'grippers', 'robot_config'}
    if set(value)-allowed:
        raise ValueError(f'Unknown robot profile fields: {sorted(set(value)-allowed)}')
    if value.get('schema_version') != 1:
        raise ValueError('Expected robot profile schema_version=1')
    for name in ('profile_id', 'model'):
        if not isinstance(value.get(name), str) or not _IDENTIFIER.fullmatch(value[name]):
            raise ValueError(f'Invalid {name}')
    arms = _names(value.get('arm_names'), 'arm_names')
    cameras = value.get('camera_tokens')
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError('camera_tokens must map camera aliases to sensor-name selectors')
    _names(list(cameras), 'camera aliases')
    if any(not isinstance(v, str) or not v.strip() for v in cameras.values()):
        raise ValueError('Camera selectors must be nonempty strings')
    primary = value.get('primary_camera')
    if primary not in cameras:
        raise ValueError('primary_camera must identify a configured camera')
    groups = _names(value.get('proprio_groups'), 'proprio_groups')
    valid_groups = set(_BASE_PROPRIO)
    for arm in arms:
        valid_groups.update(f'arm_{arm}_{suffix}' for suffix in ('qpos', 'qpos_sin', 'qpos_cos', 'qvel'))
        valid_groups.update(f'gripper_{arm}_{suffix}' for suffix in ('qpos', 'qvel'))
        valid_groups.update((f'eef_{arm}_pos', f'eef_{arm}_quat', f'grasp_{arm}'))
    if set(groups)-valid_groups:
        raise ValueError(f'Unsupported proprio groups: {sorted(set(groups)-valid_groups)}')
    initialization = value.get('initialization')
    if initialization not in ('stored_recipe', 'model_default'):
        raise ValueError('initialization must be stored_recipe or model_default')
    dimensions = {}
    for name in ('expected_action_dim', 'expected_proprio_dim'):
        dimension = value.get(name)
        if dimension is not None and (type(dimension) is not int or dimension < 1):
            raise ValueError(f'{name} must be a positive integer or null')
        dimensions[name] = dimension
    config = value.get('robot_config')
    if not isinstance(config, dict) or config.get('model', value['model']) != value['model']:
        raise ValueError('robot_config must match the profile model')
    if config.get('grasping_mode') != 'physical':
        raise ValueError('Only physical grasping profiles are supported')
    if config.get('fixed_base', False) or config.get('visual_only', False):
        raise ValueError('The task requires a physical mobile robot')
    if not isinstance(config.get('action_normalize'), bool):
        raise ValueError('robot_config must explicitly declare action_normalize')
    if 'proprio_obs' in config and config['proprio_obs'] != list(groups):
        raise ValueError('robot_config proprio_obs differs from proprio_groups')
    controllers = config.get('controller_config')
    allowed_controllers = {'base', 'trunk', 'camera'} | {f'arm_{a}' for a in arms} | {f'gripper_{a}' for a in arms}
    required_controllers = {'base'} | {f'arm_{a}' for a in arms} | {f'gripper_{a}' for a in arms}
    if (not isinstance(controllers, dict) or set(controllers)-allowed_controllers
            or not required_controllers <= set(controllers)):
        raise ValueError('Controller groups must declare the base, arms and grippers of this profile')
    if any(not isinstance(c, dict) or not isinstance(c.get('name'), str) for c in controllers.values()):
        raise ValueError('Every controller group must declare a native controller name')
    grippers = value.get('grippers')
    if not isinstance(grippers, dict) or set(grippers) != {f'gripper_{a}' for a in arms}:
        raise ValueError('grippers must declare exactly one native group for every arm')
    for arm in arms:
        name = f'gripper_{arm}';gripper = grippers[name]
        if not isinstance(gripper, dict) or set(gripper) != {'close_direction', 'close_threshold', 'open_threshold'}:
            raise ValueError(f'Invalid gripper semantics: {name}')
        direction = gripper['close_direction'];lo = gripper['close_threshold'];hi = gripper['open_threshold']
        if (direction not in ('lower', 'upper') or type(lo) not in (int, float)
                or type(hi) not in (int, float) or not math.isfinite(lo) or not math.isfinite(hi)
                or (direction == 'lower' and lo >= hi) or (direction == 'upper' and lo <= hi)):
            raise ValueError(f'Invalid close/open thresholds: {name}')
        if controllers[name]['name'] != 'MultiFingerGripperController':
            raise ValueError('This native grasp adapter supports MultiFingerGripperController; other hands need a grasp adapter')
    # Round-trip now to reject nonportable Python objects / NaN in embedded configs.
    json.dumps(value, allow_nan=False)
    return RobotProfile(value['profile_id'], value['model'], cameras, primary, groups, arms,
                        initialization, dimensions['expected_action_dim'], dimensions['expected_proprio_dim'],
                        grippers, config)


def bind_cameras(sensors, profile):
    """Require one real sensor per configured alias; never manufacture camera views."""
    profile = load_robot_profile(profile);result = {};used = set()
    for alias, token in profile.camera_tokens.items():
        matches = [(name, sensor) for name, sensor in sensors.items() if token in name]
        if len(matches) != 1:
            raise ValueError(f'Camera {alias!r}: selector {token!r} matched {len(matches)} sensors')
        name, sensor = matches[0]
        if name in used:
            raise ValueError(f'Camera aliases select the same sensor: {name}')
        if hasattr(sensor, 'modalities'):
            required = {'rgb', 'depth_linear'} if alias == profile.primary_camera else {'rgb'}
            if not required <= set(sensor.modalities):
                raise ValueError(f'Camera {alias!r} lacks required modalities {required}')
        result[alias] = sensor;used.add(name)
    return result


def validate_native_action(action, action_dim):
    value = _array(action)
    if type(action_dim) is not int or action_dim < 1:
        raise ValueError('action_dim must be positive')
    if (value.shape != (action_dim,) or value.dtype.kind not in 'iuf'
            or not np.isfinite(value).all()):
        raise ValueError(f'Expected a finite native action of shape ({action_dim},)')
    with np.errstate(over='ignore', invalid='ignore'):
        converted = value.astype(np.float32, copy=True)
    if not np.isfinite(converted).all():
        raise ValueError('Native action exceeds float32 range')
    return converted


def gripper_group_for_arm(profile, arm, controller_indices):
    profile = load_robot_profile(profile)
    if arm not in profile.arm_names:
        raise ValueError(f'Unknown arm: {arm}')
    group = f'gripper_{arm}'
    if group not in controller_indices or _array(controller_indices[group]).shape != (1,):
        raise ValueError(f'{group} requires one native scalar gripper command')
    return group


def gripper_is_closed(profile, group, action_value):
    """Command diagnostic only; None means retain the previous hysteresis state.

    This does not detect a grasp. Success must use the physical native grasp
    predicate and target contact after stepping the simulator.
    """
    profile = load_robot_profile(profile)
    if group not in profile.grippers:
        raise ValueError(f'Unknown gripper controller group: {group}')
    value = _array(action_value)
    if value.size != 1 or value.dtype.kind not in 'iuf' or not np.isfinite(value).all():
        raise ValueError('A scalar finite gripper command is required')
    value = float(value.reshape(-1)[0]);semantics = profile.grippers[group]
    if semantics['close_direction'] == 'lower':
        if value <= semantics['close_threshold']:return True
        if value >= semantics['open_threshold']:return False
    else:
        if value >= semantics['close_threshold']:return True
        if value <= semantics['open_threshold']:return False
    return None


def validate_native_robot(profile, robot):
    profile = load_robot_profile(profile)
    if getattr(robot, 'model', None) != profile.model:
        raise ValueError('Loaded robot model differs from its profile')
    if not getattr(robot, 'is_locomotion', False) or not getattr(robot, 'is_manipulation', False):
        raise ValueError('The loaded model must support locomotion and manipulation')
    if robot.grasping_mode != 'physical' or tuple(robot.arm_names) != profile.arm_names:
        raise ValueError('Loaded robot arm/grasp capabilities differ from its profile')
    if getattr(robot, '_action_normalize', profile.robot_config()['action_normalize']) != profile.robot_config()['action_normalize']:
        raise ValueError('Loaded action normalization differs from its profile')
    return profile


def native_action_spec(profile, robot, hold_action, controller_view=None):
    """Describe actual instantiated controllers, preserving their native commands."""
    profile = validate_native_robot(profile, robot);dimension = int(robot.action_dim)
    if profile.expected_action_dim is not None and dimension != profile.expected_action_dim:
        raise ValueError(f'{profile.profile_id} action dimension changed: {dimension}')
    indices = {}
    for name, values in robot.controller_action_idx.items():
        array = _array(values)
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f'Invalid action indices for {name}')
        indices[name] = array.astype(int).tolist()
    flat = [index for values in indices.values() for index in values]
    if sorted(flat) != list(range(dimension)) or 'base' not in indices or not indices['base']:
        raise ValueError('Native controller indices must partition the complete mobile action vector')
    if set(indices) != set(robot.controllers) or set(indices)-set(profile.robot_config()['controller_config']):
        raise ValueError('Loaded native controller groups differ from the configured profile')
    for arm in profile.arm_names:
        if not indices.get(f'arm_{arm}'):
            raise ValueError(f'Missing native arm controller: {arm}')
        gripper_group_for_arm(profile, arm, indices)
    if controller_view is None:
        from omnigibson.controllers import ControllerView
        controller_view = ControllerView
    controllers = {}
    for name, (group_key, unused_index) in robot.controllers.items():
        kind = controller_view.get_controller_type_str(group_key)
        if name in profile.grippers and kind != 'MultiFingerGripperController':
            raise ValueError(f'Physical grasp detection unsupported for native controller {kind}')
        if kind != profile.robot_config()['controller_config'][name]['name']:
            raise ValueError(f'Native controller type differs from profile: {name}')
        limits = controller_view.get_command_input_limits(group_key)
        controllers[name] = dict(type=kind, command_input_limits=None if limits is None else
                                 [_array(x).tolist() for x in limits])
    return dict(dimension=dimension, normalize=profile.robot_config()['action_normalize'], indices=indices,
                hold_action=validate_native_action(hold_action, dimension), action_frequency_hz=30,
                embodiment_id=profile.profile_id, robot_model=profile.model, controllers=controllers)


def proprioception_spec(profile, robot):
    """Resolve group slices from the live native robot; do not pad or retarget."""
    profile = validate_native_robot(profile, robot)
    available = robot._get_proprioception_dict()
    missing = set(profile.proprio_groups)-set(available)
    if missing:
        raise ValueError(f'Loaded robot lacks proprio groups: {sorted(missing)}')
    groups = [];chunks = [];dimension = 0
    for name in profile.proprio_groups:
        data = _array(available[name])
        if data.ndim != 1 or not len(data) or not np.isfinite(data).all():
            raise ValueError(f'Invalid native proprioception group: {name}')
        groups.append(dict(name=name, start=dimension, stop=dimension+len(data), dimension=len(data)))
        chunks.append(data)
        dimension += len(data)
    actual = _array(robot.get_proprioception()[0])
    if actual.shape != (dimension,) or not np.isfinite(actual).all():
        raise ValueError('Native proprioception does not match profile groups')
    if not np.allclose(actual, np.concatenate(chunks), rtol=1e-6, atol=1e-7):
        raise ValueError('Native proprioception order differs from profile groups')
    if profile.expected_proprio_dim is not None and dimension != profile.expected_proprio_dim:
        raise ValueError(f'{profile.profile_id} proprioception dimension changed: {dimension}')
    return dict(dimension=dimension, group_names=list(profile.proprio_groups), groups=groups)
