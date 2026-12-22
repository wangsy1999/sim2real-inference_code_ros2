from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from mini_pi import JOINTS, Policy, joint_feedback


class MiniPiTest(unittest.TestCase):
    def test_order(self):
        msg = SimpleNamespace(name=JOINTS[::-1], position=list(range(12)), velocity=list(range(12)))
        np.testing.assert_array_equal(joint_feedback(msg, 'reject')[0], np.arange(11, -1, -1))
        msg.name = []
        self.assertIsNone(joint_feedback(msg, 'reject'))
        np.testing.assert_array_equal(joint_feedback(msg, 'left_first')[0], np.r_[6:12, 0:6])

    def test_input(self):
        inputs = []
        def infer(x):
            inputs.append(x.copy())
            return np.arange(12).reshape(1, 12) * 2

        policy = Policy(infer)
        for _ in range(16):
            policy.update(np.arange(24).reshape(2, 12), np.arange(6), [-0.2, 0.1, 0.1])
        self.assertEqual(inputs[0].shape, (1, 705))
        self.assertEqual(inputs[0].dtype, np.float32)
        self.assertFalse(inputs[0][0, :658].any())
        np.testing.assert_allclose(inputs[0][0, 658:], np.r_[0, 1, -.4, .2, .1, 0:12,
                                   np.arange(12, 24)*.05, np.zeros(12), 0:6])
        np.testing.assert_allclose(inputs[1][0, 658+29:658+41], np.minimum(np.arange(12)*2, 18))
        np.testing.assert_array_equal(inputs[15][0, :47], inputs[1][0, -47:])
        policy.reset()
        self.assertFalse(policy.action.any() or policy.history.any())


if __name__ == '__main__':
    unittest.main()
