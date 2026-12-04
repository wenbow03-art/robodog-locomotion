#!/usr/bin/env python3
"""Flat model2400 ROS2 adapter. Default shadow mode; --publish sends SDK commands."""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from runtime import ROOT, Policy, Calibration, TargetGuard, Freshness


def stamp_seconds(header):
    return header.stamp.sec + header.stamp.nanosec*1e-9


def fill_command(message, names, position, kp, kd):
    message.name = list(names)
    message.position = list(position)
    message.velocity = [0.]*12
    message.effort = [0.]*12
    message.kp = list(kp)
    message.kd = list(kd)
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--publish', action='store_true', help='Publish to the actual motor command topic')
    parser.add_argument('--duration', type=float, default=0., help='0 runs until interrupted')
    parser.add_argument('--joint-topic', default='/joint_actuator_states')
    parser.add_argument('--imu-topic', default='/flat2400/imu', help='Single-writer output from imu_source_bridge')
    parser.add_argument('--motor-topic', default='/joint_actuator_commands')
    parser.add_argument('--cmd-topic', default='/flat2400/cmd_vel')
    args = parser.parse_args()
    if args.duration < 0 or not math.isfinite(args.duration):
        parser.error('duration must be finite and nonnegative')
    policy = Policy()
    calibration = Calibration(json.loads(args.calibration.read_text()), policy.contract)
    if not ((calibration.kp == 80).all() and (calibration.kd == 2).all()):
        raise ValueError('Target hardware must be approved for model2400 gains 80/2')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu
    from geometry_msgs.msg import Twist
    from std_msgs.msg import Bool
    from robot_common_interface.msg import JointCommand

    class BaselineNode(Node):
        def __init__(self):
            super().__init__('flat2400')
            if bool(self.get_parameter('use_sim_time').value):
                raise RuntimeError('Hardware adapter requires real ROS wall-clock timestamps')
            if self.resolve_topic_name(args.motor_topic) == self.resolve_topic_name('/flat2400/target_preview'):
                raise ValueError('Motor and preview topics must differ')
            if args.publish and self.count_publishers(args.motor_topic):
                raise RuntimeError('An existing motor command publisher still owns the topic')
            self.motor = self.create_publisher(JointCommand, args.motor_topic, 1) if args.publish else None
            self.preview = self.create_publisher(JointCommand, '/flat2400/target_preview', 1)
            self.freshness = Freshness()
            self.guard = TargetGuard(calibration)
            self.q = self.dq = self.omega = self.gravity = None
            self.last_position_sdk = [0.]*12
            self.start = time.monotonic()
            self.active_since = None
            self.last_tick = None
            self.last_report = 0.
            self.initial_q = None
            self.requested_vx = self.vx = 0.
            self.command_received = None
            self.fault = None
            self.count = 0
            self.subscriptions_kept = [
                self.create_subscription(JointCommand, args.joint_topic, self.joints, qos_profile_sensor_data),
                self.create_subscription(Imu, args.imu_topic, self.imu, qos_profile_sensor_data),
                self.create_subscription(Twist, args.cmd_topic, self.command, 1),
                self.create_subscription(Bool, '/flat2400/estop', self.estop, 1)]
            self.timer = self.create_timer(.02, self.tick)
            self.get_logger().info('PUBLISHING ENABLED' if args.publish else 'SHADOW ONLY: no motor commands')

        def fail(self, reason):
            if self.fault is None:
                self.fault = reason
                self.get_logger().error('LATCHED FAULT: '+reason+'; restart required')
            self.send_damping()

        def send_damping(self):
            if self.motor is not None and self.q is not None and self.count_publishers(args.motor_topic) == 1:
                msg = fill_command(JointCommand(), calibration.names, self.last_position_sdk,
                                   [0.]*12, calibration.fault_kd.tolist())
                msg.header.stamp = self.get_clock().now().to_msg()
                self.motor.publish(msg)

        def joints(self, msg):
            try:
                q, dq = calibration.joints(list(msg.name), list(msg.position), list(msg.velocity))
                self.freshness.receive('joint', time.monotonic(), stamp_seconds(msg.header))
                self.q, self.dq = q, dq
                self.last_position_sdk = calibration.sdk_target(q).tolist()
            except (ValueError, TypeError, RuntimeError) as exc:
                self.fail(str(exc))

        def imu(self, msg):
            try:
                if msg.orientation_covariance[0] == -1 or msg.angular_velocity_covariance[0] == -1:
                    raise ValueError('IMU orientation/angular velocity unavailable')
                q, w = msg.orientation, msg.angular_velocity
                omega, gravity, yaw = calibration.imu([q.x, q.y, q.z, q.w], [w.x, w.y, w.z])
                self.freshness.receive('imu', time.monotonic(), stamp_seconds(msg.header))
                self.omega, self.gravity, self.yaw = omega, gravity, yaw
            except (ValueError, TypeError, RuntimeError) as exc:
                self.fail(str(exc))

        def command(self, msg):
            values = [msg.linear.x, msg.linear.y, msg.linear.z, msg.angular.x, msg.angular.y, msg.angular.z]
            if not all(math.isfinite(v) for v in values) or not 0 <= values[0] <= .5 or any(abs(v)>1e-6 for v in values[1:]):
                self.fail('Only straight vx in [0,0.5] is supported')
                return
            self.requested_vx = values[0]
            self.command_received = time.monotonic()

        def estop(self, msg):
            if msg.data:
                self.fail('ROS stop requested')

        def tick(self):
            now = time.monotonic()
            if self.fault is not None:
                self.send_damping()
                return
            if self.q is None or self.gravity is None:
                if now-self.start > 10:
                    self.fail('No complete sensor input within 10 seconds')
                return
            try:
                self.freshness.check(now, self.get_clock().now().nanoseconds*1e-9)
                if self.count_publishers(args.imu_topic) != 1:
                    raise ValueError('IMU input must have exactly one filtered writer')
                if args.publish and self.count_publishers(args.motor_topic)>1:
                    raise ValueError('Competing motor command publisher detected')
                if self.last_tick is not None and now-self.last_tick>.06:
                    raise ValueError('Policy scheduling gap exceeded 60 ms')
                self.last_tick = now
                tilt = math.degrees(math.acos(max(-1., min(1., -float(self.gravity[2])))))
                if tilt>35.:
                    raise ValueError('Body tilt exceeds 35 degrees')
                if self.active_since is None:
                    self.active_since = now
                    self.initial_q = self.q.clone()
                    policy.reset()
                elapsed = now-self.active_since
                requested = self.requested_vx if self.command_received is not None and now-self.command_received<=.5 else 0.
                if elapsed<3.:
                    requested = 0.
                # 0.5 m/s² command ramp, never reset policy history while changing speed.
                self.vx += max(-.01, min(.01, requested-self.vx))
                target = policy.target(self.vx, self.q, self.dq, self.omega, self.gravity, self.yaw)
                # This measured-pose startup blend is a hardware adapter feature,
                # not part of the exported model or a verified hardware maneuver.
                blend = min(1., elapsed/3.)
                target = (1-blend)*self.initial_q+blend*target
                self.guard.check(target, self.q)
                if time.monotonic()-now>.02:
                    raise ValueError('Inference exceeded 20 ms control budget')
                msg = fill_command(JointCommand(), calibration.names,
                                   calibration.sdk_target(target).tolist(), calibration.kp.tolist(), calibration.kd.tolist())
                msg.header.stamp = self.get_clock().now().to_msg()
                self.preview.publish(msg)
                if self.motor is not None:
                    self.motor.publish(msg)
                self.count += 1
                if now-self.last_report>=1.:
                    self.get_logger().info('mode=%s ticks=%d vx_cmd=%.3f tilt=%.1f' %
                                           ('motor' if args.publish else 'shadow', self.count, self.vx, tilt))
                    self.last_report = now
            except (ValueError, RuntimeError) as exc:
                self.fail(str(exc))

    rclpy.init(args=[])
    node = None
    try:
        node = BaselineNode()
        while rclpy.ok() and (not args.duration or time.monotonic()-node.start<args.duration):
            rclpy.spin_once(node, timeout_sec=.02)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            # Best-effort controlled exit; cannot protect against SIGKILL/network loss.
            for _ in range(10):
                node.send_damping()
                time.sleep(.02)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 2 if node is not None and node.fault is not None else 0


if __name__ == '__main__':
    raise SystemExit(main())
