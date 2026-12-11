"""Throughput-oriented GPU inference: Koume (detector + order context) x recognizer x reading-order network (Koume context).

Goal: keep the GPU from waiting. One process owns the models and the GPU; CPU work runs in pools.

Threads and pools (see ``Pipeline``):
  loader pool (threads, W)    read + decode JPEG, INTER_AREA letterbox resize, valid vectors, grey page
  GPU thread (caller)         never reads device values: batched upload + letterbox + normalize (LUT) of
                              B pages, ONE Koume forward per batch (PSE2 logits + order context), GPU
                              threshold -> level map, async D2H into pinned memory; cross-page line
                              rectify (fast_rec.warp_batch_multi) + MaskedRecognizer over length buckets,
                              argmax on the GPU, async D2H of ids only
  dispatcher thread           waits on CUDA events in launch order, hands host copies to the CPU pool,
                              collapses CTC ids into texts
  CPU pool (W, process|thread) PSE post-process (fast_pse, C, GIL-free) + Detection quads + rectify
                              geometry; PointerOrderNet input packing (C corridor counts); Rust order decoding
  order lane (thread, own CUDA stream)  KoruriNet forward per page (its host syncs block only this lane)

Software pipelining: while the CPU pool runs PSE of batch k, the GPU runs detection of batch k+1 and
recognition of the pages of batch k-1, and the order lane runs KoruriNet of earlier pages.

Reference (same run): the established page-at-a-time path: cv2 letterbox, Koume under autocast FP16
(as eval_six_vjroda.detect_mini), kaede_data.expand, cv2 rectify + exact-length groups (FP32, REC_BATCH),
OrderReader.predict (numpy corridor counts). Every config is compared to it: micro CER (accept
<= +0.1 pt), detector line identity / IoU>=0.99 matches, recogniser differing lines, order identity.

AMP: the detector always runs under autocast (as the reference). ``amp=on`` adds FP16 autocast for
the recognizer and the reading-order network. Each AMP part has an FP32 fallback for non-finite outputs (per page / per line),
counted in the results. CPU device: AMP is forced off (GPU-only), CUDA streams/events become no-ops.

Measurements per config: for batch 1, median pages/s over independent full passes after warmup,
per-page latency and parity per timed pass. Larger batches retain the continuous timed window.
The evaluator also reports per-stage GPU spans (CUDA events), GPU busy fraction (NVML sampled every 100 ms
when available; CUDA-event union as a fallback), GPU-thread queue wait, CPU pool busy fraction, peak
GPU memory, determinism across passes. ``KERNEL_PROFILE=1``: one extra profiled pass of the best
config gives the CUPTI kernel-active fraction.

Env: ASSET_ROOT, OPENOCR, OUT_DIR, DEVICE (cuda|cpu), CONFIGS ("B:W:pool:amp[:window][@rec_policy],..."), PAGE_LIMIT,
TIMED_SECONDS, MIN_REPEATS, MAX_REPEATS, REF_WARM_PAGES, BUDGET_SECONDS, PIPELINE_T0, REC_*.
"""

import collections

import concurrent.futures as cf

import json

import multiprocessing as mp

import os

from pathlib import Path

import queue

import threading

import time

import numpy as np

HERE = Path(__file__).resolve().parent

SIZE = 1024

DET_SCORE = float(os.environ.get('MINI_SCORE_THRESHOLD', '0.85'))

REC_POLICY = os.environ.get('REC_BUCKET', 'mult:8')

REC_LINES = int(os.environ.get('REC_LINES', '128'))

REC_TOKENS = int(os.environ.get('REC_TOKENS', '8192'))

CTX_KEYS = ('lem', 'page_tokens', 'pse_prob', 'img_prob')

STAGES = ('load', 'det_prep', 'det_forward', 'det_post', 'rec_prep', 'rec_forward', 'rec_decode', 'order')

def emit(event, **values):
    print('GPU_PIPE ' + json.dumps(dict(event=event, **values), ensure_ascii=False, default=_json_default), flush=True)

def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)

def worker_paths():
    return [str(HERE)]

def amp_ctx(device, enabled):
    import torch
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(enabled and device.type == 'cuda'))

class NullEvent:
    """CPU stand-in for torch.cuda.Event(enable_timing=True): timestamps at record()."""

    def __init__(self):
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def query(self):
        return True

    def elapsed_time(self, end):
        return (end.t - self.t) * 1000

def new_event(device):
    import torch
    return torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else NullEvent()

def h2d(array, device):
    """Host numpy -> device without a host sync: staged through the pinned caching allocator."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(array))
    if device.type != 'cuda':
        return t
    return t.pin_memory().to(device, non_blocking=True)

def d2h(tensor):
    """Device -> pinned host tensor, asynchronous (valid after an event recorded later completes)."""
    import torch
    if tensor.device.type != 'cuda':
        return tensor.clone()
    out = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    out.copy_(tensor, non_blocking=True)
    return out

class _Lut:
    cache = {}

    @classmethod
    def get(cls, device):
        import torch
        from fast_det import _normalize_lut
        key = str(device)
        if key not in cls.cache:
            cls.cache[key] = (torch.from_numpy(_normalize_lut()).to(device).reshape(-1),
                              torch.arange(3, device=device).view(1, 3, 1, 1) * 256)
        return cls.cache[key]

def letterbox_batch(smalls, vys, vxs, device, size=SIZE):
    """GpuLetterbox for B pages from their CPU-resized uint8 images (h2d tensors): x[B,3,S,S], valid[B,S,S].

    Same operations as fast_det.GpuLetterbox.__call__ (canvas 255, BGR->RGB LUT gather), batched.
    """
    import torch
    lut, chan = _Lut.get(device)
    b = len(smalls)
    canvas = torch.full((b, size, size, 3), 255, dtype=torch.uint8, device=device)
    for i, s in enumerate(smalls):
        canvas[i, :s.shape[0], :s.shape[1]] = s
    idx = canvas.permute(0, 3, 1, 2).flip(1).long() + chan
    x = lut[idx]
    valid = torch.stack([vy[:, None] & vx[None, :] for vy, vx in zip(vys, vxs)])
    return x, valid

class Page:
    __slots__ = ('seq', 'pid', 'load', 'flat', 'hw', 'matrix', 'ctx', 'ctx_event', 'lines', 'geoms', 'frames',
                 'texts', 'pending_lines', 'order', 'det_fp32', 'done', 'admitted_at', 'latency_ms')

    def __init__(self, seq, pid):
        self.seq, self.pid = seq, pid
        self.load = self.flat = self.hw = self.matrix = None
        self.ctx = self.ctx_event = self.lines = self.geoms = self.frames = None
        self.texts, self.pending_lines, self.order, self.det_fp32, self.done = {}, 0, None, False, False
        self.admitted_at = self.latency_ms = 0.0

class PipelineError(RuntimeError):
    pass

class CpuPool:
    """ThreadPoolExecutor or spawn ProcessPoolExecutor running gpu_pipeline_workers functions.

    ``close()`` always leaves no child process behind (shutdown, then join/terminate/kill).
    """

    def __init__(self, kind, workers):
        import gpu_pipeline_workers as gw
        self.kind, self.workers = kind, workers
        if kind == 'process':
            self.ex = cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                             initializer=gw.init_worker, initargs=(worker_paths(),))
        elif kind == 'thread':
            gw.init_worker(worker_paths())
            self.ex = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix='cpu')
        else:
            raise ValueError(f'pool kind {kind!r}')
        self.lock = threading.Lock()
        self.busy = collections.defaultdict(float)
        self.cpu = collections.defaultdict(float)
        self.count = collections.Counter()
        self.pids = set()

    def warm(self):
        import gpu_pipeline_workers as gw
        t0 = time.perf_counter()
        pids = list(self.ex.map(gw.ping, [0.05] * (2 * self.workers)))
        return dict(seconds=time.perf_counter() - t0, distinct_workers=len(set(pids)))

    def submit(self, fn, *args, on_done=None, on_error=None):
        fut = self.ex.submit(fn, *args)

        def done(f):
            try:
                out, info = f.result()
            except BaseException as exc:   # noqa: BLE001 — forwarded to the GPU thread
                if on_error:
                    on_error(exc)
                return
            with self.lock:
                self.busy[fn.__name__] += info['wall']
                self.cpu[fn.__name__] += info['cpu']
                self.count[fn.__name__] += 1
                self.pids.add(info['pid'])
            if on_done:
                on_done(out)
        fut.add_done_callback(done)
        return fut

    def reset_stats(self):
        with self.lock:
            self.busy.clear(); self.cpu.clear(); self.count.clear()

    def stats(self):
        with self.lock:
            return dict(busy_s=dict(self.busy), cpu_s=dict(self.cpu), tasks=dict(self.count))

    def close(self):
        procs = list(getattr(self.ex, '_processes', {}).values()) if self.kind == 'process' else []
        self.ex.shutdown(wait=True, cancel_futures=True)
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)

class Pipeline:
    """One configuration: B pages per detector batch, W CPU workers (pool kind), AMP on/off."""

    def __init__(self, models, device, batch, workers, pool_kind, amp, *, order_lanes=1, max_inflight=None,
                 rec_min_pages=None, loader_threads=None, admission_limit=None, rec_policy=REC_POLICY):
        import torch
        self.m, self.device = models, device
        self.B, self.W, self.amp = batch, workers, bool(amp and device.type == 'cuda')
        parts = [x.strip() for x in os.environ.get('AMP_PARTS', 'rec,order').split(',')]
        self.amp_rec, self.amp_order = self.amp and 'rec' in parts, self.amp and 'order' in parts
        self.pool = CpuPool(pool_kind, workers)
        self.loader = cf.ThreadPoolExecutor(max_workers=loader_threads or workers, thread_name_prefix='load')
        self.max_inflight = max_inflight or max(4 * batch, 8)
        self.rec_min_pages = rec_min_pages or batch
        self.prefetch = max(2 * batch, 8)
        self.admission_limit = admission_limit or self.prefetch + self.max_inflight
        self.rec_policy = rec_policy
        self.order_lanes = order_lanes
        self.cuda = device.type == 'cuda'
        self.streams = [torch.cuda.Stream(device) for _ in range(order_lanes)] if self.cuda else [None] * order_lanes
        self.chars = models['chars']
        self.top_k = models['reader'].model.config.top_k_vis

    # ------------------------------------------------------------------------------------ lifecycle
    def warm(self):
        return self.pool.warm()

    def close(self):
        self.loader.shutdown(wait=True, cancel_futures=True)
        self.pool.close()

    # ------------------------------------------------------------------------------------ run
    def run(self, pids, measure=False, profile_window=None):
        """Process ``pids`` (a page id per sequence number); returns (outputs by seq, stats)."""
        import torch
        import gpu_pipeline_workers as gw
        self.notify = queue.Queue()
        self.dispatch_q = queue.Queue()
        self.order_q = queue.Queue()
        self.pages = [Page(i, pid) for i, pid in enumerate(pids)]
        self.next_load = 0          # next seq to submit to the loader
        self.next_det = 0           # next seq to detect
        self.loads = {}             # seq -> future
        self.inflight = 0           # detected, not finished
        self.rec_ready = []         # pages whose lines are known, waiting for recognition
        self.redo_det, self.redo_rec = [], []
        self.finished = 0
        self.errors = []
        self.events = []            # (name, start_event, end_event)
        self.stage_events = []
        self.detail = measure and self.B == 1
        self.counters = collections.Counter()
        self.wait_s = 0.0
        self.load_busy = 0.0
        self.rec_decode_s = 0.0
        self.pool.reset_stats()
        threads = [threading.Thread(target=self._dispatcher, name='dispatch', daemon=True)]
        threads += [threading.Thread(target=self._order_lane, args=(k,), name=f'order{k}', daemon=True)
                    for k in range(self.order_lanes)]
        for t in threads:
            t.start()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        base = new_event(self.device)
        base.record()
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                self._fill_loader()
                while self.finished < len(self.pages):
                    if self.errors:
                        raise PipelineError('pipeline worker failed') from self.errors[0]
                    if not self._step():
                        w0 = time.perf_counter()
                        try:
                            item = self.notify.get(timeout=5.0)
                        except queue.Empty:
                            item = None
                        self.wait_s += time.perf_counter() - w0
                        if item is not None:
                            self._handle(item)
                    self._drain()
            wall = time.perf_counter() - t0
            cpu_main = time.process_time() - cpu0
        finally:
            self.dispatch_q.put(None)
            for _ in range(self.order_lanes):
                self.order_q.put(None)
            for t in threads:
                t.join(timeout=30)
        if self.cuda:
            torch.cuda.synchronize(self.device)
        outputs = {p.seq: (p.pid, p.lines, p.texts, p.order) for p in self.pages}
        stats = dict(wall_s=wall, pages=len(self.pages), pages_per_s=len(self.pages) / wall,
                     gpu_thread_wait_s=self.wait_s, gpu_thread_wait_frac=self.wait_s / wall,
                     main_process_cpu_s=cpu_main, counters=dict(self.counters),
                     cpu_pool=self.pool.stats(), loader_busy_s=self.load_busy)
        busy = sum(stats['cpu_pool']['busy_s'].values())
        stats['cpu_pool_busy_frac'] = busy / (self.W * wall)
        stats['loader_busy_frac'] = self.load_busy / (self.W * wall)
        if measure:
            spans = collections.defaultdict(float)
            intervals = []
            for name, a, b in self.events:
                s, e = base.elapsed_time(a), base.elapsed_time(b)
                spans[name] += e - s
                intervals.append((s, e))
            stats['stage_gpu_span_ms_per_page'] = {k: v / len(self.pages) for k, v in spans.items()}
            if self.detail:
                stages = collections.Counter()
                for name, start, end in self.stage_events:
                    stages[name] += start.elapsed_time(end)
                cpu = stats['cpu_pool']['busy_s']
                stages['load'] += 1000 * self.load_busy
                stages['det_post'] += 1000 * cpu.get('pse_post', 0)
                stages['rec_decode'] += 1000 * self.rec_decode_s
                stages['order'] += spans.get('order', 0) + 1000 * sum(
                    cpu.get(k, 0) for k in ('order_prepare', 'order_decode'))
                stats['stage_ms_per_page'] = {k: stages[k] / len(self.pages) for k in STAGES}
                stats['page_ms'] = [p.latency_ms for p in self.pages]
            stats['gpu_event_busy_frac'] = union_length(intervals) / (wall * 1000)
            if self.cuda:
                stats['peak_gpu_mb'] = torch.cuda.max_memory_allocated(self.device) / 2**20
        return outputs, stats

    # ------------------------------------------------------------------------------------ scheduling
    def _fill_loader(self):
        import gpu_pipeline_workers as gw
        while (self.next_load < len(self.pages)
               and self.next_load - self.next_det < self.prefetch
               and self.next_load - self.finished < self.admission_limit):
            seq = self.next_load
            self.pages[seq].admitted_at = time.perf_counter()
            fut = self.loader.submit(gw.load_page, self.pages[seq].pid, SIZE)
            fut.add_done_callback(lambda f: self.notify.put(('loaded', None)))
            self.loads[seq] = fut
            self.next_load += 1
            self.counters['max_admitted_pages'] = max(self.counters['max_admitted_pages'],
                                                       self.next_load - self.finished)

    def _loads_ready(self):
        n = min(self.B, len(self.pages) - self.next_det)
        if n <= 0 or self.next_det + n > self.next_load:
            return False
        return all(self.loads[self.next_det + i].done() for i in range(n))

    def _step(self):
        if self.redo_det:
            pages = self.redo_det[:self.B]
            del self.redo_det[:self.B]
            self._launch_det(pages, fp32=True)
            return True
        if self.redo_rec:
            if self.B == 1:
                page = self.redo_rec[0][0]
                items = [item for item in self.redo_rec if item[0] is page]
                self.redo_rec = [item for item in self.redo_rec if item[0] is not page]
            else:
                items, self.redo_rec = self.redo_rec, []
            self._launch_rec_items(items, amp=False)
            return True
        if len(self.rec_ready) >= self.rec_min_pages:
            self._launch_rec()
            return True
        if self.inflight + self.B <= self.max_inflight and self._loads_ready():
            n = min(self.B, len(self.pages) - self.next_det)
            pages = []
            for i in range(n):
                page = self.pages[self.next_det + i]
                out, info = self.loads.pop(page.seq).result()
                self.load_busy += info['wall']
                page.load = out
                pages.append(page)
            self.next_det += n
            self.inflight += n
            self._fill_loader()
            self._launch_det(pages)
            return True
        if self.rec_ready:      # nothing else to launch now: flush whatever is ready
            self._launch_rec()
            return True
        return False

    def _drain(self):
        while True:
            try:
                item = self.notify.get_nowait()
            except queue.Empty:
                return
            self._handle(item)

    def _handle(self, item):
        kind, payload = item
        if kind == 'loaded':
            return
        if kind == 'error':
            self.errors.append(payload)
        elif kind == 'pse':
            page, res = payload
            page.lines, page.geoms, page.frames = res['lines'], res['geoms'], res['frames']
            page.load = None
            if page.lines:
                page.pending_lines = len(page.lines)
                self.rec_ready.append(page)
            else:
                self._finish(page, [])
        elif kind == 'redo_det':
            self.redo_det.append(payload)
        elif kind == 'redo_rec':
            self.redo_rec.extend(payload)
        elif kind == 'done':
            page, order = payload
            self._finish(page, order)

    def _finish(self, page, order):
        page.latency_ms = (time.perf_counter() - page.admitted_at) * 1000
        page.order = order
        page.ctx = page.flat = page.load = None
        page.done = True
        self.inflight -= 1
        self.finished += 1
        self._fill_loader()

    def _error(self, exc):
        self.notify.put(('error', exc))

    def _stage_mark(self, name=None, start=None):
        if not self.detail:
            return None
        end = new_event(self.device)
        end.record()
        if start is not None:
            self.stage_events.append((name, start, end))
        return end

    # ------------------------------------------------------------------------------------ detection
    def _launch_det(self, pages, fp32=False):
        import torch
        from koume_image_model import koume_context
        dev = self.device
        if len(pages) > self.B:
            raise PipelineError('detector launch exceeds configured page batch')
        prep_start = self._stage_mark()
        smalls = [h2d(p.load['small'], dev) for p in pages]
        vys = [h2d(p.load['vy'], dev) for p in pages]
        vxs = [h2d(p.load['vx'], dev) for p in pages]
        for p in pages:
            p.hw, p.matrix = (p.load['h'], p.load['w']), p.load['matrix']
            if p.flat is None:   # grey page for the recogniser, padded like fast_rec.pad_page
                g = h2d(p.load['gray'], dev)
                p.flat = torch.nn.functional.pad(g.to(torch.int32), (1, 1, 1, 1), value=255).reshape(-1)
                p.load['gray'] = None
        start, end = new_event(dev), new_event(dev)
        start.record()
        x, valid = letterbox_batch(smalls, vys, vxs, dev)
        forward_start = self._stage_mark('det_prep', prep_start)
        with amp_ctx(dev, not fp32):
            ctx = koume_context(self.m['det'], x, valid)
        post_start = self._stage_mark('det_forward', forward_start)
        tl = ctx['text_logits']
        prob = tl.float()[:, :2].sigmoid() * valid[:, None]
        above = prob > .5
        level = above[:, 0].to(torch.uint8)
        level = level + (above[:, 1] & (level == 1)).to(torch.uint8)
        finite = torch.isfinite(tl.float()).flatten(1).all(1) & torch.isfinite(ctx['lem']).flatten(1).all(1)
        level_h, prob_h, finite_h = d2h(level), d2h(prob[:, 0].contiguous()), d2h(finite)
        self._stage_mark('det_post', post_start)
        end.record()
        self.events.append(('detect', start, end))
        self.counters['det_batches'] += 1
        self.counters['det_max_pages_per_launch'] = max(self.counters['det_max_pages_per_launch'], len(pages))
        self.counters['det_pages_fp32_fallback'] += len(pages) if fp32 else 0
        for i, p in enumerate(pages):
            p.ctx = {k: ctx[k][i:i + 1] for k in CTX_KEYS}
            p.ctx_event = end
            p.det_fp32 = fp32
        self.dispatch_q.put((end, lambda: self._det_done(pages, level_h, prob_h, finite_h, fp32)))

    def _det_done(self, pages, level_h, prob_h, finite_h, fp32):
        import gpu_pipeline_workers as gw
        level, prob, finite = level_h.numpy(), prob_h.numpy(), finite_h.numpy()
        for i, p in enumerate(pages):
            if not finite[i] and not fp32:
                self.notify.put(('redo_det', p))
                continue
            if not finite[i] and self.B == 1:
                raise PipelineError(f'non-finite FP32 detector output on {p.pid}')
            ld = p.load
            nh, nw = ld['nh'], ld['nw']    # outside the letterboxed page every kernel is 0 (valid mask)
            args = (np.ascontiguousarray(level[i, :nh, :nw]), np.ascontiguousarray(prob[i, :nh, :nw]),
                    ld['inverse'], ld['h'], ld['w'], p.pid, DET_SCORE)
            self.pool.submit(gw.pse_post, *args, on_done=lambda res, p=p: self.notify.put(('pse', (p, res))),
                             on_error=self._error)

    # ------------------------------------------------------------------------------------ recognition
    def _launch_rec(self):
        if self.B == 1:
            pages = [self.rec_ready.pop(0)]
        else:
            pages, self.rec_ready = self.rec_ready, []
        items = [(p, j) for p in pages for j in range(len(p.lines))]
        self._launch_rec_items(items, amp=self.amp_rec)

    def _launch_rec_items(self, items, amp):
        import torch
        from fast_rec import plan_batches, warp_batch_multi, CROSS, FRAME
        dev = self.device
        pages, page_index = [], {}
        for p, _ in items:
            if p.seq not in page_index:
                page_index[p.seq] = len(pages)
                pages.append(p)
        if self.B == 1 and len(pages) != 1:
            raise PipelineError('batch 1 recognition received multiple pages')
        self.counters['rec_max_pages_per_launch'] = max(self.counters['rec_max_pages_per_launch'], len(pages))
        bases, off = [], 0
        for p in pages:
            bases.append(off)
            off += p.flat.numel()
        flat = torch.cat([p.flat for p in pages]) if len(pages) > 1 else pages[0].flat
        frames = [p.frames[j] for p, j in items]
        dirs = [p.lines[j].direction for p, j in items]
        start = new_event(dev)
        start.record()
        launched = []
        for direction, length, idx in plan_batches(frames, dirs, self.rec_policy, REC_LINES, REC_TOKENS):
            prep = self._stage_mark()
            meta = np.zeros((len(idx), 5), np.int64)   # base, H, W, crop_w, crop_h
            inv = np.zeros((len(idx), 3, 3), np.float64)
            for r, i in enumerate(idx):
                p, j = items[i]
                g = p.geoms[j]
                inv[r] = g[0]
                meta[r] = (bases[page_index[p.seq]], p.hw[0], p.hw[1], g[1], g[2])
                cross, along = (g[1], g[2]) if direction == 'vertical' else (g[2], g[1])
                if cross != CROSS or along > length * FRAME:
                    raise ValueError('line geometry does not fit its bucket')
            fr_host = [frames[i] for i in idx]
            meta_d, inv_d, fr_d = h2d(meta, dev), h2d(inv, dev), h2d(np.asarray(fr_host, np.int64), dev)
            x = warp_batch_multi(flat, meta_d[:, 0], meta_d[:, 1:3], inv_d, meta_d[:, 3], meta_d[:, 4], length, direction)
            forward = self._stage_mark('rec_prep', prep)
            with amp_ctx(dev, amp):
                logits = self.m['masked'](x, fr_d, direction, frames_host=fr_host)[0]
            decode = self._stage_mark('rec_forward', forward)
            lf = logits.float()
            ids = lf.softmax(-1).max(-1).indices.to(torch.int32)      # == vertical_rec.greedy's argmax
            finite = torch.isfinite(lf).flatten(1).all(1)
            launched.append(([items[i] for i in idx], fr_host, d2h(ids), d2h(finite)))
            self._stage_mark('rec_decode', decode)
            self.counters['rec_batches'] += 1
            self.counters['rec_lines'] += len(idx)
            self.counters['rec_valid_frames'] += sum(fr_host)
            self.counters['rec_padded_frames'] += length * len(idx)
            if not amp and self.amp_rec:
                self.counters['rec_lines_fp32_fallback'] += len(idx)
        end = new_event(dev)
        end.record()
        self.events.append(('recognize', start, end))
        self.dispatch_q.put((end, lambda: self._rec_done(launched, amp)))

    def _rec_done(self, launched, amp):
        import gpu_pipeline_workers as gw
        decode_started = time.perf_counter()
        redo = []
        for batch_items, fr_host, ids_h, finite_h in launched:
            ids, finite = ids_h.numpy(), finite_h.numpy()
            seqs = gw.ctc_collapse(ids, fr_host)
            for (p, j), seq, ok in zip(batch_items, seqs, finite):
                if amp and not ok:
                    redo.append((p, j))
                    continue
                if not ok and self.B == 1:
                    raise PipelineError(f'non-finite FP32 recognizer output on {p.pid}')
                p.texts[p.lines[j].line_id] = ''.join(self.chars[c] for c in seq)
                p.pending_lines -= 1
                if p.pending_lines == 0:
                    self._submit_order(p)
        if redo:
            self.notify.put(('redo_rec', redo))
        self.rec_decode_s += time.perf_counter() - decode_started

    # ------------------------------------------------------------------------------------ order
    def _submit_order(self, page):
        import gpu_pipeline_workers as gw
        self.pool.submit(gw.order_prepare, page.lines, page.texts, page.matrix, SIZE, self.top_k,
                         on_done=lambda res, p=page: self.order_q.put((p, res)), on_error=self._error)

    def _order_lane(self, k):
        import torch
        import gpu_pipeline_workers as gw
        stream = self.streams[k]
        model = self.m['reader'].model
        dev = self.device
        with torch.inference_mode():
            while True:
                item = self.order_q.get()
                if item is None:
                    return
                page, (ids, inputs) = item
                try:
                    use = torch.cuda.stream(stream) if stream is not None else _null()
                    with use:
                        if stream is not None:
                            stream.wait_event(page.ctx_event)
                            for t in page.ctx.values():
                                t.record_stream(stream)
                        start, end = new_event(dev), new_event(dev)
                        start.record(stream) if stream is not None else start.record()
                        inp = to_device(inputs, dev)
                        nxt, prv = self._order_forward(model, inp, page.ctx)
                        end.record(stream) if stream is not None else end.record()
                    self.events.append(('order', start, end))
                    self.counters['order_max_pages_per_launch'] = 1
                    self.pool.submit(gw.order_decode, ids, nxt, prv,
                                     on_done=lambda order, p=page: self.notify.put(('done', (p, order))),
                                     on_error=self._error)
                except BaseException as exc:  # noqa: BLE001
                    self._error(exc)

    def _order_forward(self, model, inp, ctx):
        import torch
        if self.amp_order:
            try:
                with amp_ctx(self.device, True):
                    out = model(inp, ume_ctx=ctx)
                nxt, prv = out['next_logits'].float(), out['prev_logits'].float()
                if bool(torch.isfinite(nxt).all() & torch.isfinite(prv).all()):   # sync: this lane only
                    return nxt.cpu().numpy(), prv.cpu().numpy()
                self.counters['order_pages_fp32_fallback'] += 1
            except (RuntimeError, TypeError) as exc:
                self.counters['order_amp_errors'] += 1
                self.counters['order_pages_fp32_fallback'] += 1
                emit('order_amp_error', error=repr(exc)[:300])
        out = model(inp, ume_ctx=ctx)
        return out['next_logits'].float().cpu().numpy(), out['prev_logits'].float().cpu().numpy()

    # ------------------------------------------------------------------------------------ dispatcher
    def _dispatcher(self):
        while True:
            item = self.dispatch_q.get()
            if item is None:
                return
            event, fn = item
            try:
                event.synchronize()
                fn()
            except BaseException as exc:  # noqa: BLE001
                self._error(exc)

def to_device(obj, dev):
    """Nested dict / list of CPU tensors -> ``dev`` (same values; prepare_order_inputs output)."""
    import torch
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, dev) for v in obj)
    return obj

class _null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

def union_length(intervals):
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total
