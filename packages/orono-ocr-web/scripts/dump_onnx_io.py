"""Dump the real input/output names, shapes and dtypes of the cached Orono ONNX graphs (read-only).

Usage (repo root):
  uv run --locked --extra onnx --project research/orono-torch python packages/orono-ocr-web/scripts/dump_onnx_io.py \
      [--onnx-dir ~/.cache/orono-cpu-bench/cache/onnx] > packages/orono-ocr-web/test/fixtures/onnx-io-contract.json
Hashes are SHA-256 of the files so that a later model swap is visible in the fixture.
"""
import argparse
import hashlib
import json
from pathlib import Path

import onnxruntime as ort

GRAPHS = {
    'koume_int8_light': 'koume_mixed/koume_fused.int8_light.fdaf1e2ff0.onnx',
    'koume_fp32': 'koume_fused.fp32.onnx',
    'kibinago_vertical_int8': 'kibinago.vertical.conv_linear.onnx',
    'kibinago_horizontal_int8': 'kibinago.horizontal.conv_linear.onnx',
    'kibinago_vertical_fp32': 'kibinago.vertical.fp32.onnx',
    'kibinago_horizontal_fp32': 'kibinago.horizontal.fp32.onnx',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx-dir', type=Path, default=Path.home() / '.cache/orono-cpu-bench/cache/onnx')
    args = ap.parse_args()
    out = {}
    for name, rel in GRAPHS.items():
        path = args.onnx_dir / rel
        session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        out[name] = dict(
            file=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            inputs=[dict(name=i.name, shape=i.shape, type=i.type) for i in session.get_inputs()],
            outputs=[dict(name=o.name, shape=o.shape, type=o.type) for o in session.get_outputs()],
        )
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
