#!/usr/bin/env python3
"""Read-only ROS telemetry. HTTP never calls into the inference node."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from threading import Lock, Thread
from time import monotonic


def attitude(msg):
    q = msg.orientation
    x, y, z, w = q.x, q.y, q.z, q.w
    if not any((x, y, z, w)) or msg.orientation_covariance[0] == -1:
        return [None] * 3
    return list(map(math.degrees, [
        math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
        math.asin(max(-1, min(1, 2*(w*y-z*x)))),
        math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
    ]))


class Telemetry:
    def __init__(self):
        self.lock = Lock()
        self.latest = {}

    def record(self, key, values):
        data = [v if v is not None and math.isfinite(v) else None for v in values]
        with self.lock:
            now = monotonic()
            self.latest[key] = (now, data)

    def snapshot(self):
        with self.lock:
            now = monotonic()
            result = {key: values for key, (stamp, values) in self.latest.items()
                      if now - stamp < 1}
            return result


def left_first(values):
    """Mini Pi reports right then left for each group of twelve."""
    data = list(values)
    if len(data) not in (12, 24):
        return []
    return [data[start + (i + 6) % 12] for start in range(0, len(data), 12) for i in range(12)]


def body_rates(msg):
    v = msg.angular_velocity
    return [None]*3 if msg.angular_velocity_covariance[0] == -1 else [v.x, v.y, v.z]


def handler(telemetry, page):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                body, mime = page, 'text/html'
            elif self.path == '/api/live':
                body = json.dumps(telemetry.snapshot(), allow_nan=False).encode()
                mime = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime + '; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return Handler


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from sensor_msgs.msg import Imu, JointState
    from std_msgs.msg import Float64MultiArray
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init()
    node = rclpy.create_node('rl_web_monitor')
    data = Telemetry()

    def watch(kind, topic, key, extract):
        node.create_subscription(kind, topic, lambda msg: data.record(key, extract(msg)),
                                 qos_profile_sensor_data)

    watch(Imu, '/yesense_imu/imu', 'angles', attitude)
    watch(Imu, '/yesense_imu/imu', 'rates', body_rates)
    mini = node.declare_parameter('mini_pi', False).value
    if mini:
        watch(Float64MultiArray, '/rl_joint_feedback', 'joints', lambda m: left_first(m.data))
    else:
        watch(JointState, '/sim2real_master_node/rbt_state', 'joints',
              lambda m: list(m.position[:12]) + [None]*max(0, 12-len(m.position)) + list(m.velocity[:12]))
    watch(Float64MultiArray, '/rl_target_position', 'target',
          lambda m: left_first(m.data) if mini else m.data)

    share = Path(get_package_share_directory('hightorque_rl_inference'))
    page = (share / 'web/index.html').read_bytes()
    server = ThreadingHTTPServer(('127.0.0.1', 8080), handler(data, page))
    Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info('只读监控 http://127.0.0.1:8080')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
