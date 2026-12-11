#!/usr/bin/env python3
"""Orono turbo: PyTorch/CUDA top-speed mode of the Orono Tiny models (not ONNX).

Koume (detector, FP16 autocast) x Kibinago (recognizer) x reading order (NDL block XY-cut by
default, Koruri Gold107+O7 optionally) on a software-pipelined GPU scheduler: batched detection,
CPU post-processing in a spawn process pool, cross-page masked recognition batches and (Koruri) the
order network on its own CUDA stream.

Research tool for bulk OCR on a warmed GPU. Model loading, CUDA warm-up and process-pool start are
not part of the reported pages/s. Output: one Orono OCR document per input image, the format of the
orono-ocr CLI.

    python turbo/orono_turbo.py --weights-dir weights/ --batch-size 16 --workers 4 pages/*.jpg -o out/

Precision (``--precision``): mixed = detector FP16 autocast, Kibinago and Koruri FP32 (default);
fp16 = all under FP16 autocast (non-finite outputs fall back to FP32); fp32 = all FP32, TF32 off.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE / 'lib') not in sys.path:
    sys.path.insert(0, str(HERE / 'lib'))

import gpu_pipeline as gp  # noqa: E402

VERSION = '0.1.0'
# FP32 safetensors from the Hugging Face weights folder (pytorch/fp32/). SHA-256 checked on load.
FILES = dict(
    koume=('koume-2.3m.safetensors', '9f56040d9ae45be3467634ba5f4976f4c962f53ebfce19c0114130d455810118'),
    koume_image=('koume-image-head.safetensors', '7d6bfaf029d3c7d69256d1020c0a6cf8cf877f945310f79c3a97fce640dedaf9'),
    kibinago=('kibinago-2.06m.safetensors', 'f03590a16a52763ff9bb2e781d6d6a10f9d9f541dc97a9cc5dc64a6fa21eb35c'),
    koruri=('koruri-7.2m-gold107-o7.safetensors', '69eef6008efda214bb10c1a27627433afe3276ebe058c706623c89bd5e0c34eb'),
)
ORDERS = ('ndl-xycut', 'koruri')
PRECISIONS = ('mixed', 'fp16', 'fp32')
NDL_MODEL = dict(name='NDLOCR-Lite block XY-cut', version='d001dad2013ceabb5736ff8d637474e443eb73c2', backend='rule',
                 source_sha256='5c5790d0a85beff5c1a1246e0369daa9a15a12f50e312f1e9b0e332d74b34f94')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_weights(key, weights_dir):
    """(state dict, metadata dict) of one safetensors file, after its SHA-256 check."""
    from safetensors import safe_open
    name, digest = FILES[key]
    path = Path(weights_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f'{path} (download the Orono turbo weights; see turbo/README.md)')
    if sha256(path) != digest:
        raise ValueError(f'{path}: SHA-256 differs from the pinned file')
    with safe_open(str(path), framework='pt') as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
        meta = {k: json.loads(v) for k, v in (f.metadata() or {}).items() if k.startswith('orono_')}
    return state, meta, path


def build_detector(weights_dir):
    from koume_image_model import KoumeImageDetector
    state, meta, p1 = read_weights('koume', weights_dir)
    head, _, p2 = read_weights('koume_image', weights_dir)
    cfg = meta['orono_config']
    det = KoumeImageDetector(None, channels=cfg['channels'], blocks=cfg['lem_blocks'], kernels=2,
                             neck=cfg.get('neck', 'rsefpn'))
    det.load_state_dict({**state, **head}, strict=True)
    return det, [p1, p2]


def build_recognizer(weights_dir, key='kibinago'):
    state, meta, path = read_weights(key, weights_dir)
    arch, head = meta['orono_arch'], meta.get('orono_head_options') or {}
    glyph, seen = state['glyph'], state['seen'].squeeze(1)
    from orono_medaka import MedakaRecognizer
    if arch.get('kind') != 'medaka':
        raise ValueError(f'unexpected recognizer arch {arch}')
    rec = MedakaRecognizer(glyph, seen, local_layers=arch.get('local_layers', 3),
                           global_layers=arch.get('global_layers', 1), width=192, heads=arch.get('heads', 3),
                           hidden=arch.get('hidden', 512), kernel=arch.get('kernel', 5), head_options=head)
    missing, _ = rec.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f'recognizer missing keys {missing[:5]}')
    return rec, meta['orono_chars'], path


def build_order(weights_dir):
    from koruri_net import KoruriNet, KoruriConfig
    state, meta, path = read_weights('koruri', weights_dir)
    net = KoruriNet(KoruriConfig(**meta['orono_config']))
    net.load_state_dict(state, strict=True)
    return net, path


def load_models(weights_dir, device, *, order='ndl-xycut', precision='mixed'):
    """Load and verify the models; returns the dict gpu_pipeline.Pipeline expects."""
    import torch
    from fast_rec import MaskedRecognizer
    if order not in ORDERS or precision not in PRECISIONS:
        raise ValueError(f'order {order!r} / precision {precision!r}')
    if precision == 'fp32':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    det, paths = build_detector(weights_dir)
    det = det.to(device).eval()
    rec, chars, rec_path = build_recognizer(weights_dir)
    rec = rec.to(device).eval()
    paths.append(rec_path)
    reader, order_params = None, 0
    if order == 'koruri':
        net, order_path = build_order(weights_dir)
        net = net.to(device).eval()
        reader = SimpleNamespace(model=net)
        order_params = sum(p.numel() for p in net.parameters())
        paths.append(order_path)
    half, full = (('torch_cuda_fp16_autocast', 'torch_cuda_fp32') if device.type == 'cuda'
                  else ('torch_cpu_fp32', 'torch_cpu_fp32'))
    prec = dict(mixed=(half, full, full), fp16=(half, half, half), fp32=(full, full, full))[precision]
    digest = {p.name: sha256(p) for p in paths}
    info = dict(
        detector=dict(name='Koume', version=digest[FILES['koume'][0]], backend=prec[0], frame='axis_aligned',
                      image_head_sha256=digest[FILES['koume_image'][0]]),
        recognizer=dict(name='Kibinago', version=digest[FILES['kibinago'][0]], backend=prec[1]),
        reading_order=dict(NDL_MODEL) if order == 'ndl-xycut' else
        dict(name='Koruri Gold107+O7', version=digest[FILES['koruri'][0]], backend=prec[2]))
    return dict(det=det, rec=rec, masked=MaskedRecognizer(rec), chars=chars, reader=reader, info=info,
                order=order, precision=precision, files=digest,
                params=dict(det=sum(p.numel() for p in det.parameters()),
                            rec=sum(p.numel() for p in rec.parameters()), order=order_params))


class TurboPipeline(gp.Pipeline):
    """gpu_pipeline.Pipeline over image paths, with NDL XY-cut or Koruri reading order."""

    def __init__(self, models, device, batch, workers, *, admission_limit=None, rec_policy='max', pool='process'):
        m = dict(models)
        ndl = models['order'] == 'ndl-xycut'
        if ndl:   # the base class reads top_k from the order model; NDL has none
            m['reader'] = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(top_k_vis=0)))
        precision = models['precision']
        super().__init__(m, device, batch, workers, pool, precision == 'fp16', order_lanes=0 if ndl else 1,
                         admission_limit=admission_limit, rec_policy=rec_policy)
        self.ndl = ndl
        self.det_amp = precision != 'fp32' and self.cuda
        self.amp_rec = self.amp_order = precision == 'fp16' and self.cuda

    def run_paths(self, paths, measure=False):
        """Process image paths; returns ([(path, (h, w), lines, texts, order)], stats)."""
        ids = [str(p) for p in paths]
        outputs, stats = self.run(ids, measure=measure)
        rows = []
        for seq in range(len(ids)):
            pid, lines, texts, order = outputs[seq]
            rows.append((pid, self.pages[seq].hw, lines, texts, order))
        return rows, stats

    def _launch_det(self, pages, fp32=False):
        return super()._launch_det(pages, fp32=fp32 or not self.det_amp)

    def _submit_order(self, page):
        if not self.ndl:
            return super()._submit_order(page)
        import orono_turbo_workers as tw
        h, w = page.hw
        self.pool.submit(tw.order_ndl, page.lines, w, h,
                         on_done=lambda order, p=page: self.notify.put(('done', (p, order))), on_error=self._error)


def document(path, hw, lines, texts, order, info):
    """Orono OCR document 1.0 (as the orono-ocr CLI) for one image."""
    from orono_document import build_document
    by_id = {line.line_id: line for line in lines}
    rows = []
    for line_id in order:
        line = by_id[line_id]
        local = 'line:' + line_id.rsplit(':', 1)[1]
        rows.append(dict(id=f'0:{local}', quad=[[float(x), float(y)] for x, y in line.quad],
                         orientation=line.direction, text=texts[line_id], confidence=None,
                         detection_score=min(1.0, max(0.0, float(line.score)))))
    page = dict(page=0, width=int(hw[1]), height=int(hw[0]), lines=rows)
    return build_document(Path(path).name, [page], {k: dict(v) for k, v in info.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(prog='orono_turbo', description=__doc__.split('\n\n')[0])
    ap.add_argument('inputs', nargs='+', type=Path, help='image files (JPEG/PNG; no PDF)')
    ap.add_argument('-o', '--output', type=Path, required=True, help='output directory (one file per input)')
    ap.add_argument('--weights-dir', type=Path, default=Path(os.environ.get('ORONO_TURBO_WEIGHTS', 'weights')),
                    help='folder with the FP32 safetensors (default: $ORONO_TURBO_WEIGHTS or ./weights)')
    ap.add_argument('--order', choices=ORDERS, default='ndl-xycut')
    ap.add_argument('--precision', choices=PRECISIONS, default='mixed')
    ap.add_argument('--batch-size', type=int, default=16, help='pages per detector batch (default 16)')
    ap.add_argument('--workers', type=int, default=4, help='CPU post-processing processes (default 4)')
    ap.add_argument('--window', type=int, default=0,
                    help='max pages admitted at once (0: automatic; 3 is the fastest for --batch-size 1)')
    ap.add_argument('--rec-bucket', default='max', help='recognition padding policy: max | mult:N (default max)')
    ap.add_argument('--format', choices=('json', 'text', 'markdown'), default='json')
    ap.add_argument('--device', default='cuda', help='cuda (default) or cpu (functional check only; slow)')
    ap.add_argument('--warmup', type=int, default=0, help='process the first N inputs once before the timed run')
    ap.add_argument('--version', action='version', version=f'%(prog)s {VERSION}')
    args = ap.parse_args(argv)
    import cv2
    import torch
    from orono_export import export_document
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA is not available (use --device cpu only for a functional check)')
    for p in args.inputs:
        if not p.is_file():
            ap.error(f'not a file: {p}')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    models = load_models(args.weights_dir, device, order=args.order, precision=args.precision)
    pipe = TurboPipeline(models, device, args.batch_size, args.workers, admission_limit=args.window or None,
                         rec_policy=args.rec_bucket)
    try:
        pipe.warm()
        if args.warmup:
            pipe.run_paths(args.inputs[:args.warmup])
        startup = time.perf_counter() - t0
        rows, stats = pipe.run_paths(args.inputs, measure=True)
    finally:
        pipe.close()
    args.output.mkdir(parents=True, exist_ok=True)
    ext = dict(json='json', text='txt', markdown='md')[args.format]
    for path, hw, lines, texts, order in rows:
        doc = document(path, hw, lines, texts, order, models['info'])
        (args.output / f'{Path(path).stem}.{ext}').write_text(export_document(doc, args.format) + '\n', encoding='utf-8')
    print(json.dumps(dict(pages=len(rows), startup_s=round(startup, 3), wall_s=round(stats['wall_s'], 3),
                          pages_per_s=round(stats['pages_per_s'], 3), peak_gpu_mb=stats.get('peak_gpu_mb'),
                          order=args.order, precision=args.precision, batch=args.batch_size, workers=args.workers)),
          file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
