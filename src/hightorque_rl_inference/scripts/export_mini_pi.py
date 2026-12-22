"""Rebuild the non-quantized RK3588 model and compare simulator vs ONNX."""
from pathlib import Path

import numpy as np
from rknn.api import RKNN
from mini_pi import Policy, load_model


def check(code):
    if code != 0:
        raise RuntimeError(f'RKNN failed: {code}')


def main():
    root = Path(__file__).resolve().parents[1] / 'policy'
    source = root / 'mini_pi.onnx'
    reference = Policy(load_model(source))
    rknn = RKNN()
    try:
        check(rknn.config(target_platform='rk3588', float_dtype='float16'))
        check(rknn.load_onnx(model=str(source)))
        check(rknn.build(do_quantization=False))
        check(rknn.export_rknn(str(root / 'mini_pi_rk3588.rknn')))
        check(rknn.init_runtime())
        errors = []
        rng = np.random.default_rng(42)
        for _ in range(32):
            reference.update(rng.normal(0, 0.2, (2, 12)), rng.normal(0, 0.1, 6), [0.1, 0, 0])
            data = reference.history.reshape(1, 705)
            result, = rknn.inference(inputs=[data])
            if result.shape != (1, 12) or not np.isfinite(result).all():
                raise ValueError('Invalid RKNN output')
            errors.append(np.abs(np.clip(result[0], -18, 18) - reference.action))
        print('32 frames, absolute error: mean', np.mean(errors), 'max', np.max(errors))
    finally:
        rknn.release()


if __name__ == '__main__':
    main()
