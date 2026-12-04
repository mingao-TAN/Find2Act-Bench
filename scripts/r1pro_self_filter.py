"""CPU-only R1Pro depth self-filter for navigation, using public robot feedback.

Camera extrinsics and base_pose share the observation's odometry frame.
base_pose is (x, y, yaw); camera coordinates use +X right, +Y up, -Z forward,
as in the existing OmniGibson RGB-D navigation adapter. Depth is in meters.
Only the returned depth copy changes. RGB, proprioception and actions do not.

The installed URDF and cuRobo collision-sphere YAML are read lazily, not copied.
The 61-value schema has no wheel/steering angles. Their nominal zero angles are
used only for the small wheel spheres; the default 2 cm padding covers the
wheel sphere centers' at-most-1 cm rotation uncertainty. Base roll/pitch and
vertical drift are not present in the planar odometry input.
"""
from functools import lru_cache
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    c, s = np.cos(angle), np.sin(angle)
    return c*np.eye(3) + (1.-c)*np.outer(axis, axis) + s*skew


def _origin_transform(node):
    transform = np.eye(4)
    if node is not None:
        transform[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        roll, pitch, yaw = np.fromstring(node.get('rpy', '0 0 0'), sep=' ')
        transform[:3, :3] = (_rotation([0., 0., 1.], yaw) @
                             _rotation([0., 1., 0.], pitch) @
                             _rotation([1., 0., 0.], roll))
    return transform


@lru_cache(maxsize=8)
def _camera_rays(height, width, intrinsics):
    v, u = np.indices((height, width), dtype=np.float64)
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = pixels @ np.linalg.inv(np.asarray(intrinsics).reshape(3, 3)).T
    rays[..., 1:] *= -1.  # Image +Y down/+Z forward -> OmniGibson camera frame.
    rays.setflags(write=False)
    return rays.reshape(-1, 3)


class R1ProSelfFilter:
    """Forward kinematics and physical-link collision spheres, rooted at base_link."""

    def __init__(self, urdf_path, collision_spheres_path):
        self.urdf_path = Path(urdf_path)
        self.collision_spheres_path = Path(collision_spheres_path)
        root = ET.parse(self.urdf_path).getroot()
        children = {}
        for joint in root.findall('joint'):
            kind = joint.get('type')
            if kind not in ('fixed', 'revolute', 'continuous', 'prismatic'):
                raise ValueError(f'Unsupported R1Pro joint type: {kind}')
            axis_node = joint.find('axis')
            axis = np.fromstring('1 0 0' if axis_node is None else axis_node.get('xyz'), sep=' ')
            record = (joint.get('name'), joint.find('parent').get('link'),
                      joint.find('child').get('link'), kind,
                      _origin_transform(joint.find('origin')), axis)
            children.setdefault(record[1], []).append(record)
        self.joints = []

        def visit(parent):
            for record in children.get(parent, []):
                self.joints.append(record)
                visit(record[2])

        visit('base_link')
        config = yaml.safe_load(self.collision_spheres_path.read_text())
        spheres = config['robot_cfg']['kinematics']['collision_spheres']
        self.sphere_links = tuple(link for link, rows in spheres.items() for _ in rows)
        self._local_centers = np.array([row['center'] for rows in spheres.values() for row in rows], dtype=np.float64)
        self._radii = np.array([row['radius'] for rows in spheres.values() for row in rows], dtype=np.float64)

    def link_transforms(self, proprio):
        """Return installed URDF link transforms in base_link, with no IK or simulator."""
        state = np.asarray(proprio, dtype=np.float64).reshape(-1)
        if state.shape != (61,) or not np.isfinite(state).all():
            raise ValueError('Expected finite 61-dimensional R1Pro proprioception')
        positions = {f'torso_joint{i+1}': state[53+i] for i in range(4)}
        for side, arm_start, finger_start in [('left', 3, 24), ('right', 28, 49)]:
            positions.update({f'{side}_arm_joint{i+1}': state[arm_start+i] for i in range(7)})
            positions.update({f'{side}_gripper_finger_joint{i+1}': state[finger_start+i] for i in range(2)})
        transforms = {'base_link': np.eye(4)}
        for name, parent, child, kind, origin, axis in self.joints:
            transform = transforms[parent] @ origin
            if kind != 'fixed':
                if name in positions:
                    value = positions[name]
                elif name.startswith(('steer_motor_joint', 'wheel_motor_joint')):
                    value = 0.  # These encoders are absent from the public 61-value schema.
                else:
                    raise ValueError(f'No public proprio mapping for R1Pro joint {name}')
                motion = np.eye(4)
                if kind == 'prismatic':
                    motion[:3, 3] = axis*value
                else:
                    motion[:3, :3] = _rotation(axis, value)
                transform = transform @ motion
            transforms[child] = transform
        return transforms

    def collision_spheres(self, proprio):
        """Return (centers[N,3], radii[N]) in base_link, without padding.

        Only the YAML's physical-link spheres are used; its empty attached-object
        sphere slots are not filled using any object pose or ground truth.
        """
        transforms = self.link_transforms(proprio)
        centers = np.stack([transforms[link][:3, :3] @ center + transforms[link][:3, 3]
                            for link, center in zip(self.sphere_links, self._local_centers)])
        return centers, self._radii.copy()

    def mask_robot_depth(self, depth, K, camera_R, camera_t, base_pose, proprio, padding=.02):
        """Return a depth copy with points inside padded robot spheres set to NaN."""
        source = np.asarray(depth)
        if source.ndim != 2:
            raise ValueError('Depth must be a two-dimensional array in meters')
        if not np.isfinite(padding) or padding < 0:
            raise ValueError('Sphere padding must be finite and nonnegative')
        output = np.array(source, dtype=np.result_type(source.dtype, np.float32), copy=True, order='C')
        valid = np.flatnonzero(np.isfinite(output.ravel()) & (output.ravel() > 0.))
        if not len(valid):
            return output
        K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        camera_R = np.asarray(camera_R, dtype=np.float64).reshape(3, 3)
        camera_t = np.asarray(camera_t, dtype=np.float64).reshape(3)
        base_pose = np.asarray(base_pose, dtype=np.float64).reshape(3)
        rays = _camera_rays(*output.shape, tuple(K.ravel()))
        points = rays[valid]*output.ravel()[valid, None]
        points = points @ camera_R.T + camera_t
        c, s = np.cos(base_pose[2]), np.sin(base_pose[2])
        base_R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        points = (points-np.array([base_pose[0], base_pose[1], 0.])) @ base_R
        centers, radii = self.collision_spheres(proprio)
        radii = radii + padding
        low = np.min(centers-radii[:, None], axis=0)
        high = np.max(centers+radii[:, None], axis=0)
        nearby = np.flatnonzero(np.all((points >= low) & (points <= high), axis=1))
        center_norm = np.einsum('ij,ij->i', centers, centers)
        for start in range(0, len(nearby), 4096):
            indices = nearby[start:start+4096]
            batch = points[indices]
            squared_distance = (np.einsum('ij,ij->i', batch, batch)[:, None] + center_norm[None, :]
                                - 2.*np.einsum('ij,kj->ik', batch, centers))
            inside = np.any(squared_distance <= radii[None, :]**2, axis=1)
            output.ravel()[valid[indices[inside]]] = np.nan
        return output


@lru_cache(maxsize=2)
def _load_self_filter(urdf_path, collision_spheres_path):
    return R1ProSelfFilter(urdf_path, collision_spheres_path)


def get_self_filter(data_path=None):
    """Lazy model cache, following the same local asset-path overrides as the demo."""
    data = Path(data_path if data_path is not None else os.environ.get(
        'B1K_DATA_PATH', os.environ.get('OMNIGIBSON_DATA_PATH', ROOT/'data'))).expanduser().resolve()
    model = data/'omnigibson-robot-assets/models/r1pro'
    return _load_self_filter(str(model/'urdf/r1pro.urdf'), str(model/'curobo/r1pro_description_curobo_arm.yaml'))


def mask_robot_depth(depth, K, camera_R, camera_t, base_pose, proprio, padding=.02):
    """Navigation-only public entry point; never mutates the supplied observations."""
    return get_self_filter().mask_robot_depth(depth, K, camera_R, camera_t, base_pose, proprio, padding)
