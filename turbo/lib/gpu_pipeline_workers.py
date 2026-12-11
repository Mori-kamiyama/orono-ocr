"""CPU work of the GPU throughput pipeline (gpu_pipeline.py), usable from threads or spawned processes.

Every function here is module level (picklable for a ``spawn`` ProcessPoolExecutor), never touches
CUDA, and returns plain numpy / python values. Each one reproduces a piece of the reference path:

* ``load_page``     cv2.imread + the CPU half of ``fast_det.GpuLetterbox`` (INTER_AREA resize, valid
                    vectors) + the grey page used for rectification.
* ``pse_post``      ``detect_mini``'s post-processing from the GPU-thresholded level map
                    (``fast_det.expand_masks`` with crop: bit-identical to ``kaede_data.expand``), the
                    Detection quads, and each line's rectify geometry / frame count (``fast_rec``).
* ``order_prepare`` ``prepare_order_inputs`` on the CPU (torch.as_tensor of numpy features only, so moving
                    the tensors to the GPU afterwards gives the same values as building them there).
* ``order_decode``  ``RustMaxRegret.order`` (OrderReader.predict's decoder) on next/prev logits.
"""

import os

import sys

import time

import numpy as np

_STATE = {}

def init_worker(paths, corridor_c=True):
    """Process-pool initializer: import paths, single-threaded cv2/torch, C corridor counts."""
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    import cv2
    cv2.setNumThreads(1)
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    if corridor_c:
        import fast_order
        try:
            fast_order.install()      # C corridor counts when turbo/lib/fast_order_native.so is built
        except (FileNotFoundError, OSError):
            pass                      # numpy fallback (same values)
    _STATE['init'] = True
    return os.getpid()

def ping(seconds=0.0):
    """Warm-up task (imports done by the initializer); returns the worker pid."""
    if seconds:
        time.sleep(seconds)
    return os.getpid()

def _timed(fn):
    import functools

    @functools.wraps(fn)     # module-level qualname: picklable for the spawn pool
    def wrapper(*args, **kwargs):
        t0, c0 = time.perf_counter(), time.process_time()
        out = fn(*args, **kwargs)
        return out, dict(wall=time.perf_counter() - t0, cpu=time.process_time() - c0, pid=os.getpid())
    return wrapper

def letterbox_parts(image, size):
    """CPU half of GpuLetterbox(resize='cpu'): resized uint8 page, geometry and valid vectors."""
    import cv2
    from fast_det import _valid_vectors, letterbox_geometry
    h, w = image.shape[:2]
    matrix, inverse, nh, nw = letterbox_geometry(h, w, size)
    small = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    vy, vx = _valid_vectors(h, w, size, matrix)
    return dict(small=np.ascontiguousarray(small), vy=vy, vx=vx, matrix=matrix, inverse=inverse,
                h=h, w=w, nh=nh, nw=nw)

@_timed
def load_page(path, size=1024):
    import cv2
    data = np.fromfile(path, dtype=np.uint8)            # read from disk on every pass
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)        # == cv2.imread
    if image is None:
        raise FileNotFoundError(path)
    out = letterbox_parts(image, size)
    out['gray'] = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return out

def lines_from_polys(polys, inverse, h, w, pid):
    """detect_mini's quad construction from expand() polygons (same order, same filtering)."""
    from orono_contract import Detection
    from orono_pages import map_quad
    lines = []
    for polygon, score in polys:
        x0, y0 = polygon.min(0)
        x1, y1 = polygon.max(0)
        if min(x1 - x0, y1 - y0) < 2:
            continue
        quad = map_quad(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), inverse)
        quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
        lines.append(Detection(f'{pid}:{len(lines):04d}', tuple(map(tuple, quad.tolist())),
                               float(score), 'vertical' if y1 - y0 >= x1 - x0 else 'horizontal'))
    return lines

def level_to_maps(level, channels=2):
    """Nested kernels from the per-pixel level count (maps[k] = level > k), as fast_det.gpu_masks."""
    return np.stack([(level > k).view(np.uint8) for k in range(channels)])

@_timed
def pse_post(level, prob0, inverse, h, w, pid, score_threshold, min_area=8):
    """Lines + rectify geometry from one page's level map (uint8 HxW) and text probability (float32 HxW).

    Returns dict(lines, geoms=[(inverse3x3, width, height)], frames=[int]).
    """
    import fast_det
    import fast_rec
    maps = level_to_maps(level)
    polys = fast_det.expand_masks(maps, prob0, score_threshold, min_area, crop=True)
    lines = lines_from_polys(polys, inverse, h, w, pid)
    geoms = [fast_rec.rectify_geometry(line) for line in lines]
    frames = [fast_rec.line_frames(g, line.direction) for g, line in zip(geoms, lines)]
    return dict(lines=lines, geoms=geoms, frames=frames)

def canvas_quads(lines, matrix):
    from orono_pages import map_quad
    if not lines:
        return np.zeros((0, 4, 2), np.float32)
    quads = np.asarray([line.quad for line in lines], dtype=np.float32).reshape(-1, 4, 2)
    return np.stack([map_quad(q, matrix) for q in quads])

@_timed
def order_prepare(lines, texts, matrix, size, top_k):
    """OrderReader.predict's input packing on the CPU; returns (box ids, dict of CPU tensors)."""
    from order_features import _as_quads, prepare_order_inputs
    ids = [line.line_id for line in lines]
    q = _as_quads(canvas_quads(lines, matrix))
    inputs = prepare_order_inputs(q, size, size, orientations=[line.direction for line in lines],
                                   scores=np.asarray([line.score for line in lines], np.float32),
                                   texts=[texts[x] for x in ids], rec_scores=None, top_k=top_k, device='cpu')
    return ids, inputs

@_timed
def order_decode(ids, next_np, prev_np):
    """OrderReader.predict's final step (filter_noise_threshold=None): the decoded box-id order."""
    import orono_turbo_workers
    ordered, _ = orono_turbo_workers.decoder().order(ids, next_np, prev_np)
    return list(ordered)

def ctc_collapse(ids, frames):
    """Greedy CTC on argmax ids [B,T] (int), valid frames per row -> list of char-index lists.

    Same rule as vertical_rec.greedy: drop blanks (0) and repeats, index - 1.
    """
    out = []
    for row, n in zip(ids, frames):
        r = np.asarray(row[:n], dtype=np.int64)
        if not len(r):
            out.append([])
            continue
        keep = (r != 0) & np.concatenate([[True], r[1:] != r[:-1]])
        out.append((r[keep] - 1).tolist())
    return out
