#!/usr/bin/env python3
"""Mini Pi 12-DOF inference. Only diagnostic topics are published."""
import math
from pathlib import Path
from time import monotonic

import numpy as np


JOINTS = [side + '_' + joint + '_joint' for side in ('r', 'l')
          for joint in ('hip_pitch', 'hip_roll', 'thigh', 'calf', 'ankle_pitch', 'ankle_roll')]
PERIOD = 0.02


def joint_feedback(msg, unnamed_order):
    names = list(msg.name)
    if names and all(names.count(name) == 1 for name in JOINTS):
        indices = [names.index(name) for name in JOINTS]
    elif not any(name in JOINTS for name in names) and unnamed_order != 'reject':
        indices = list(range(12))
        if unnamed_order == 'left_first':
            indices = indices[6:] + indices[:6]
    else:
        return None
    if min(len(msg.position), len(msg.velocity)) <= max(indices):
        return None
    return np.array([[values[i] for i in indices] for values in (msg.position, msg.velocity)])


def imu_feedback(msg):
    q, v = msg.orientation, msg.angular_velocity
    quat = np.array([q.x, q.y, q.z, q.w])
    norm = np.linalg.norm(quat)
    if (not np.isfinite(norm) or norm < 1e-6 or msg.orientation_covariance[0] == -1
            or msg.angular_velocity_covariance[0] == -1):
        return None
    x, y, z, w = quat / norm
    return np.array([v.x, v.y, v.z,
                     math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     math.asin(np.clip(2*(w*y-z*x), -1, 1)),
                     math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))])


def load_model(path):
    if str(path).endswith('.rknn'):
        from rknnlite.api import RKNNLite
        engine = RKNNLite()
        if engine.load_rknn(str(path)) != 0 or engine.init_runtime() != 0:
            engine.release()
            raise RuntimeError('RKNN initialization failed')

        def infer(data):
            outputs = engine.inference(inputs=[data])
            if not outputs or len(outputs) != 1:
                raise RuntimeError('RKNN inference failed')
            return outputs[0]

        return infer

    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    inp, = session.get_inputs()
    out, = session.get_outputs()
    if (inp.shape != [1, 705] or out.shape != [1, 12] or
            inp.type != 'tensor(float)' or out.type != 'tensor(float)'):
        raise ValueError('需要 float32 [1,705] → [1,12] 的 Mini Pi 策略')
    return lambda data: session.run([out.name], {inp.name: data})[0]


class Policy:
    def __init__(self, infer, cycle=0.4):
        if not math.isfinite(cycle) or cycle <= 0:
            raise ValueError('cycle_time must be positive')
        self.infer = infer
        self.cycle = cycle
        self.history = np.zeros((15, 47), dtype=np.float32)
        self.action = np.zeros(12, dtype=np.float32)
        self.reset()

    def reset(self):
        self.step = 0
        self.history.fill(0)
        self.action.fill(0)

    def update(self, joints, imu, cmd):
        phase = 2 * math.pi * self.step * PERIOD / self.cycle
        velocity = np.clip(cmd, [-0.3, -0.3, -0.3], [0.6, 0.3, 0.3])
        frame = np.concatenate(([math.sin(phase), math.cos(phase)], velocity * [2, 2, 1],
                                joints[0], joints[1] * 0.05, self.action, imu))
        if not np.isfinite(frame).all():
            raise ValueError('Invalid observation')
        self.history[:-1] = self.history[1:]
        self.history[-1] = np.clip(frame, -18, 18)
        output = self.infer(self.history.reshape(1, 705))
        if output.shape != (1, 12) or not np.isfinite(output).all():
            raise ValueError('Invalid action')
        self.action[:] = np.clip(output[0], -18, 18)
        self.step += 1


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from ament_index_python.packages import get_package_share_directory
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64MultiArray

    rclpy.init()
    node = rclpy.create_node('mini_pi_dry_run')
    share = Path(get_package_share_directory('hightorque_rl_inference'))
    path = node.declare_parameter('model_path', str(share / 'policy/mini_pi_rk3588.rknn')).value
    order = node.declare_parameter('unnamed_order', 'reject').value
    if order not in ('reject', 'left_first', 'right_first'):
        raise ValueError('unnamed_order must be reject, left_first or right_first')
    policy = Policy(load_model(path), node.declare_parameter('cycle_time', 0.4).value)
    log = node.get_logger()
    log.info(f'Mini Pi DRY RUN | {path} | 15 × 47 → 12 | 50 Hz | cycle={policy.cycle}')
    sensors = {}
    cmd = np.zeros(3)

    def receive(key, values):
        if values is None or not np.isfinite(values).all():
            if key not in sensors or sensors[key] is not None:
                log.warning(f'无效 {key}，检查关节名称、位置、速度及 IMU 有效性')
            sensors[key] = None
            return
        sensors[key] = (monotonic(), values)

    def command(msg):
        values = [msg.linear.x, msg.linear.y, msg.angular.z]
        cmd[:] = values if np.isfinite(values).all() else 0

    node.create_subscription(JointState, '/sim2real_master_node/rbt_state',
                             lambda m: receive('joint', joint_feedback(m, order)), qos_profile_sensor_data)
    node.create_subscription(Imu, '/yesense_imu/imu',
                             lambda m: receive('imu', imu_feedback(m)), qos_profile_sensor_data)
    node.create_subscription(Twist, '/cmd_vel', command, qos_profile_sensor_data)
    pubs = {name: node.create_publisher(Float64MultiArray, '/rl_' + name, 2)
            for name in ('observation', 'action', 'policy_input', 'joint_feedback', 'target_position')}

    def tick():
        joint, imu = sensors.get('joint'), sensors.get('imu')
        if not joint or not imu or monotonic() - min(joint[0], imu[0]) >= 1:
            if policy.step:
                log.warning('传感器中断，暂停空跑并清空历史')
                policy.reset()
            return
        policy.update(joint[1], imu[1], cmd)
        for key, values in [('observation', policy.history[-1]), ('action', policy.action),
                            ('target_position', policy.action * 0.25),
                            ('joint_feedback', joint[1].ravel()), ('policy_input', policy.history.ravel())]:
            pubs[key].publish(Float64MultiArray(data=values.tolist()))

    node.create_timer(PERIOD, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
