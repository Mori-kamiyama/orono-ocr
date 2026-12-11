"""Generate the JS parity fixtures from the Python reference (`orono_pages.letterbox`, `orono_contract.rectify`).

Writes `test/fixtures/golden.json`. Run from the repo root with the orono-torch environment and
`PYTHONPATH=research/scripts`:
  PYTHONPATH=research/scripts uv run --locked --extra onnx --project research/orono-torch python \
      packages/orono-ocr-web/scripts/gen_golden.py > packages/orono-ocr-web/test/fixtures/golden.json
The synthetic images use the same closed-form pattern as `test/io.test.mjs` (`pattern`).
"""
import json
import types

import cv2
import numpy as np

from orono_contract import rectify
from orono_pages import letterbox


def pattern(width, height):
    y, x = np.mgrid[0:height, 0:width]
    chans = [(x * 7 + y * 13 + c * 50 + ((x * y) % 17) * 3) % 256 for c in range(3)]
    return np.stack(chans, -1).astype(np.uint8)


def main():
    out = {'letterbox': [], 'rectify': []}
    for (w, h, size) in [(200, 130, 64), (37, 91, 64), (20, 14, 64), (151, 151, 64)]:
        canvas, matrix, _ = letterbox(pattern(w, h), size)
        out['letterbox'].append(dict(width=w, height=h, size=size, matrix=[float(matrix[0, 0]), float(matrix[1, 1])],
                                     canvas=canvas.reshape(-1).tolist()))
    gray_w, gray_h = 240, 180
    gray = cv2.cvtColor(pattern(gray_w, gray_h), cv2.COLOR_RGB2GRAY)
    out['gray'] = dict(width=gray_w, height=gray_h, data=gray.reshape(-1).tolist())
    for direction, quad in [('horizontal', [[20.0, 30.0], [180.0, 30.0], [180.0, 52.0], [20.0, 52.0]]),
                            ('vertical', [[60.0, 10.0], [84.0, 10.0], [84.0, 150.0], [60.0, 150.0]]),
                            ('horizontal', [[5.5, 100.25], [41.0, 100.25], [41.0, 117.75], [5.5, 117.75]])]:
        line = types.SimpleNamespace(direction=direction, quad=quad)
        crop, _, _ = rectify(gray, line)
        out['rectify'].append(dict(direction=direction, quad=quad, shape=list(crop.shape), crop=crop.reshape(-1).tolist()))
    print(json.dumps(out, separators=(',', ':')))


if __name__ == '__main__':
    main()
