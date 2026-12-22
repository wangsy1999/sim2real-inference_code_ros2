import json
from pathlib import Path
import sys
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'web'))
import monitor


class MonitorTest(unittest.TestCase):
    @patch('monitor.monotonic')
    def test_timeout(self, clock):
        data = monitor.Telemetry()
        clock.return_value = 1
        data.record('target', [0.] * 12)
        self.assertEqual(data.snapshot()['target'], [0.] * 12)
        clock.return_value = 2
        self.assertEqual(data.snapshot(), {})

    def test_left_first(self):
        self.assertEqual(monitor.left_first(range(12)), list(range(6, 12))+list(range(6)))
        self.assertEqual(monitor.left_first(range(24))[12:], list(range(18, 24))+list(range(12, 18)))

    def test_rates(self):
        imu = SimpleNamespace(angular_velocity=SimpleNamespace(x=1, y=2, z=3),
                              angular_velocity_covariance=[0]*9)
        self.assertEqual(monitor.body_rates(imu), [1, 2, 3])
        imu.angular_velocity_covariance[0] = -1
        self.assertEqual(monitor.body_rates(imu), [None]*3)

    def test_orientation(self):
        q = SimpleNamespace(x=0, y=0, z=2**-0.5, w=2**-0.5)
        imu = SimpleNamespace(orientation=q, orientation_covariance=[0]*9)
        self.assertAlmostEqual(monitor.attitude(imu)[2], 90)

    def test_http(self):
        data = monitor.Telemetry()
        page = Path(monitor.__file__).with_name('index.html').read_bytes()
        data.record('target', [float('nan')] + [1.] * 11)
        with monitor.ThreadingHTTPServer(('127.0.0.1', 0), monitor.handler(data, page)) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                url = 'http://127.0.0.1:%d' % server.server_port
                with urlopen(url, timeout=2) as response:
                    self.assertEqual(response.read(), page)
                with urlopen(url + '/api/live', timeout=2) as response:
                    self.assertEqual(json.load(response)['target'], [None] + [1.] * 11)
            finally:
                server.shutdown()
                thread.join()


if __name__ == '__main__':
    unittest.main()
