"""CPU inference and calibrated SDK conversion. No Isaac Gym or ROS dependency."""
import hashlib
import json
import math
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent


def vector(value, length, label):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(label+' must have '+str(length)+' entries')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value):
        raise ValueError(label+' contains missing/nonfinite values')
    return torch.tensor(value, dtype=torch.float32)


def rotation_xyzw(q):
    q = vector(q, 4, 'IMU quaternion')
    if not .9 <= float(q.square().sum()) <= 1.1:
        raise ValueError('IMU quaternion not normalized')
    x, y, z, w = q/q.norm()
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))).reshape(3, 3)


class Calibration:
    def __init__(self, data, contract):
        if data.get('calibrated') is not True or not data.get('robot_id'):
            raise ValueError('Fill measured calibration and robot_id; calibrated must be true')
        mapping = data['joint_mapping']
        expected = contract['joint_names']
        sdk_names = [leg+'_'+joint+'_JOINT' for leg in ('RL','RR','FL','FR')
                     for joint in ('ABAD','HIP','KNEE')]
        if len(mapping) != 12:
            raise ValueError('Exactly 12 joint mappings required')
        for index, (entry, ref) in enumerate(zip(mapping, expected)):
            if entry['policy_index'] != index or entry['urdf'] != ref or entry['sdk'] != sdk_names[index]:
                raise ValueError('Joint name/order mismatch at '+str(index))
        self.names = [v['sdk'] for v in mapping]
        self.sign = vector([v['sdk_to_urdf_sign'] for v in mapping], 12, 'joint signs')
        if not bool((self.sign.abs() == 1).all()):
            raise ValueError('Signs must be -1 or +1')
        self.offset = vector([v['sdk_to_urdf_offset_rad'] for v in mapping], 12, 'joint offsets')
        matrix = data['rotation_body_from_imu']
        if not isinstance(matrix, list) or len(matrix) != 3:
            raise ValueError('Measured rotation_body_from_imu 3x3 required')
        self.rotation = torch.stack([vector(row, 3, 'IMU rotation row') for row in matrix])
        if not torch.allclose(self.rotation@self.rotation.T, torch.eye(3), atol=1e-5) or abs(float(torch.det(self.rotation))-1)>1e-5:
            raise ValueError('IMU extrinsic must be a proper rotation')
        if data.get('imu_world_up') not in ('ENU', 'NED'):
            raise ValueError('imu_world_up must be measured ENU or NED')
        self.gravity_world = torch.tensor([0., 0., -1. if data['imu_world_up']=='ENU' else 1.])
        for key in ('kp', 'kd', 'fault_kd', 'joint_lower_urdf', 'joint_upper_urdf', 'max_target_step_rad'):
            setattr(self, key, vector(data[key], 12, key))
        if not bool((self.joint_lower_urdf < self.joint_upper_urdf).all()):
            raise ValueError('Invalid calibrated joint limits')
        if not bool((self.kp>0).all() and (self.kd>=0).all() and (self.fault_kd>=0).all() and (self.max_target_step_rad>0).all()):
            raise ValueError('Invalid gains or target-step limits')

    def joints(self, names, position, velocity):
        if len(names)!=12 or len(set(names))!=12 or set(names)!=set(self.names):
            raise ValueError('Missing, duplicate or unexpected SDK joint names')
        q = vector(position, 12, 'joint positions')
        dq = vector(velocity, 12, 'joint velocities')
        order = torch.tensor([names.index(n) for n in self.names])
        return self.sign*q[order]+self.offset, self.sign*dq[order]

    def sdk_target(self, target):
        return self.sign*(target-self.offset)

    def imu(self, quaternion, omega):
        world_from_imu = rotation_xyzw(quaternion)
        gravity = self.rotation @ world_from_imu.T @ self.gravity_world
        forward = (world_from_imu @ self.rotation.T)[:, 0]
        yaw = math.atan2(float(forward[1]), float(forward[0])) * -float(self.gravity_world[2])
        return self.rotation @ vector(omega, 3, 'IMU angular velocity'), gravity, yaw


class Policy:
    def __init__(self, root=ROOT):
        self.contract = json.loads((root/'policy_contract.json').read_text())
        path = root/'policy.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.contract['model_sha256']:
            raise ValueError('Model SHA256 mismatch')
        torch.set_num_threads(1)
        self.model = torch.jit.load(str(path), map_location='cpu').eval()
        with torch.no_grad():
            for vx in (0., .2):
                h = torch.zeros(1, 270)
                h[:, 0] = vx*2
                for _ in range(20):
                    self.model(h)
        self.reset()

    def reset(self):
        self.history = torch.zeros(1, 270)
        self.previous_action = torch.zeros(12)
        self.heading = None

    @torch.no_grad()
    def target(self, vx, q, dq, omega, gravity, yaw):
        if not 0 <= vx <= .5 or not math.isfinite(yaw):
            raise ValueError('Invalid straight command or heading')
        for value, count in zip((q,dq,omega,gravity), (12,12,3,3)):
            if value.shape != (count,) or not torch.isfinite(value).all():
                raise ValueError('Bad observation tensor')
        if vx == 0 or self.heading is None:
            self.heading = yaw
        error = self.heading-yaw
        wz = max(-.2, min(.2, math.atan2(math.sin(error), math.cos(error)))) if vx > .05 else 0.
        frame = torch.cat((torch.tensor([vx*2.,0.,wz]),omega*.25,gravity,q,dq*.05,self.previous_action))
        self.history = torch.cat((frame[None], self.history[:, :-45]), 1).clamp(-100.,100.)
        action, target, kp, kd = self.model(self.history)
        if not all(torch.isfinite(x).all() for x in (action,target,kp,kd)):
            raise ValueError('Nonfinite model output')
        if not ((kp == 80).all() and (kd == 2).all()):
            raise ValueError('Unexpected export gains')
        self.previous_action = action[0].clone()
        return target[0]


class TargetGuard:
    def __init__(self, calibration):
        self.c = calibration
        self.last = None

    def check(self, target, measured):
        if not torch.isfinite(target).all():
            raise ValueError('Nonfinite target')
        for value in (target, measured):
            if not bool(((value>=self.c.joint_lower_urdf)&(value<=self.c.joint_upper_urdf)).all()):
                raise ValueError('Calibrated joint limit exceeded')
        previous = measured if self.last is None else self.last
        if bool(((target-previous).abs()>self.c.max_target_step_rad).any()):
            raise ValueError('Calibrated per-tick target-step limit exceeded')
        self.last = target.clone()


class Freshness:
    def __init__(self, timeout=.1, max_skew=.04):
        self.timeout, self.max_skew = timeout, max_skew
        self.samples = {}
        self.last_source = {}

    def receive(self, kind, receipt, source_stamp):
        if not math.isfinite(source_stamp) or source_stamp <= 0:
            raise ValueError('Sensor source timestamp must be positive')
        if kind in self.last_source and source_stamp <= self.last_source[kind]:
            raise ValueError('Repeated or backwards sensor timestamp')
        self.samples[kind] = (receipt, source_stamp)
        self.last_source[kind] = source_stamp

    def check(self, now, ros_now):
        if set(self.samples) != {'joint', 'imu'}:
            raise ValueError('Waiting for joint and IMU messages')
        for receipt, stamp in self.samples.values():
            if now-receipt > self.timeout or not -.02 <= ros_now-stamp <= self.timeout:
                raise ValueError('Sensor data stale or clock mismatch')
        if abs(self.samples['joint'][1]-self.samples['imu'][1]) > self.max_skew:
            raise ValueError('Joint/IMU timestamp skew too large')
