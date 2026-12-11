"""Write `assets/vocab.json` for the browser CTC decoder from a recognizer checkpoint (read-only).

The recognizers output 8708 classes: index 0 is the CTC blank and index c is chars[c - 1] (8707 characters,
`mac_cpu_e2e.Engine.recognize`). The JSON array therefore has length 8708 with "" at index 0. Kibinago, Maguro and
Shirauo share the same dictionary; the script checks that when several checkpoints are given.

Usage (repo root):
  uv run --locked --extra onnx --project research/orono-torch python packages/orono-ocr-web/scripts/export_vocab.py \
      ~/.cache/orono-cpu-bench/models/kibinago-step0233000.pt [more.pt ...] \
      --out packages/orono-ocr-web/assets/vocab.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    chars = None
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=False)
        current = list(state['chars'])
        if chars is None:
            chars = current
        elif current != chars:
            raise SystemExit(f'dictionary differs in {path}')
        print(f'{path.name}: {len(current)} chars, checkpoint sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}')
    vocab = [''] + chars
    if len(vocab) != 8708:
        raise SystemExit(f'expected 8708 classes, got {len(vocab)}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(vocab, ensure_ascii=False, separators=(',', ':'))
    args.out.write_text(text, encoding='utf-8')
    print(f'wrote {args.out} ({len(vocab)} entries, sha256 {hashlib.sha256(text.encode()).hexdigest()})')


if __name__ == '__main__':
    main()
