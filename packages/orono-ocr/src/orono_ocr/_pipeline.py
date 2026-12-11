"""ONNX inference for Koume INT8 light and Kibinago INT8."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ._models import GOLD5_ROLE, read_vocab, verify_bundle
from ._order import NdlXYCut
from ._pse import polygons
from .runtime import RuntimeTuning

CANVAS_SIZE = 1024
CONTEXT_SIZE = CANVAS_SIZE // 4
MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


@dataclass(frozen=True)
class Detection:
    line_id: str
    quad: np.ndarray
    score: float
    direction: str


def _letterbox_canvas(rgb):
    height, width = rgb.shape[:2]
    scale = CANVAS_SIZE / max(height, width)
    nh, nw = max(1, round(height * scale)), max(1, round(width * scale))
    matrix = np.diag([nw / width, nh / height, 1.]).astype(np.float32)
    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 255, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    # Separable nearest-neighbor affine mask. Rounding at the content edges
    # follows warpAffine, so it can differ from a plain [:nh, :nw] rectangle.
    vx = cv2.warpAffine(np.ones((1, width), np.uint8), matrix[:2], (CANVAS_SIZE, 1), flags=cv2.INTER_NEAREST)
    vy = cv2.warpAffine(np.ones((height, 1), np.uint8), matrix[:2], (1, CANVAS_SIZE), flags=cv2.INTER_NEAREST)
    valid = (vy.astype(bool) & vx.astype(bool))[None]
    return canvas, valid, np.linalg.inv(matrix)


def _letterbox(rgb):
    canvas, valid, inverse = _letterbox_canvas(rgb)
    pixels = (canvas.astype(np.float32) / 255 - MEAN) / STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]), valid, inverse


def _rotated_quad(points):
    rect = cv2.minAreaRect(points)
    if min(rect[1]) <= 0:
        lo, hi = points.min(axis=0), points.max(axis=0)
        return np.float32([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    quad = cv2.boxPoints(rect)
    dx, dy = (quad - quad.mean(axis=0)).T
    quad = quad[np.argsort(np.arctan2(dy, dx))]
    edges = np.roll(quad, -1, axis=0) - quad
    start = int(np.argmax(edges[:, 0] / np.maximum(np.linalg.norm(edges, axis=1), 1e-8)))
    return np.roll(quad, -start, axis=0)


def _rectify(gray, line):
    quad = line.quad
    w = (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3])) / 2
    h = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
    scale = 64 / (w if line.direction == "vertical" else h)
    width, height = max(2, round(w * scale)), max(2, round(h * scale))
    dest = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(quad, dest)
    return cv2.warpPerspective(gray, matrix, (width, height), borderValue=255)



class Detector:
    def __init__(self, path, sha, tuning, *, gold5=False):
        self.session = tuning.create_session(path, intra_threads=tuning.det_threads)
        self.logits_name = "text_logits"
        self.output_names = [self.logits_name]
        if gold5:
            self.output_names += ["lem", "page_tokens", "image_logits"]
        missing = set(self.output_names) - {output.name for output in self.session.get_outputs()}
        if missing:
            raise ValueError(f"Koume detector ONNX is missing required outputs: {', '.join(sorted(missing))}")
        self.model = dict(name="Koume", version=sha, backend="onnx_cuda" if tuning.device == "cuda" else "onnx_int8_light",
                          frame="rotated", onnx_sha256=sha)

    def run_page(self, image):
        pixels, valid, inverse = _letterbox(np.asarray(image))
        return self.session.run(self.output_names, {"x": pixels, "valid": valid}), valid, inverse

    def detect(self, image):
        values, valid, inverse = self.run_page(image)
        logits = values[0][0, :2].astype(np.float32, copy=False)
        # Sigmoid > 0.5 is equivalent to positive logits for these graphs.
        # Score only foreground pixels, where the sigmoid exponent cannot overflow.
        kernels = np.ascontiguousarray((logits > 0) & valid[0], dtype=np.uint8)
        kernels[1] &= kernels[0]
        probabilities = 1 / (1 + np.exp(-np.maximum(logits[0], 0)))

        lines = []
        for polygon, score in polygons(kernels, probabilities, min_area=8, min_score=.85):
            if np.ptp(polygon, axis=0).min() < 2:
                continue
            canvas = _rotated_quad(polygon)
            horizontal = np.linalg.norm(canvas[3] - canvas[0]) < np.linalg.norm(canvas[1] - canvas[0])
            quad = np.c_[canvas, np.ones(4)].dot(inverse.T)[:, :2].astype(np.float32)
            quad = np.ascontiguousarray(np.clip(quad, [0, 0], [image.width - 1, image.height - 1]),
                                        dtype=np.float32)
            if cv2.contourArea(quad) < 1:
                continue
            direction = "horizontal" if horizontal else "vertical"
            lines.append(Detection(f"line:{len(lines):04d}", quad, score, direction))
        context = None
        if lines and len(values) > 1:
            text_logits, lem, page_tokens, image_logits = values
            expected_shapes = (
                (1, 2, CANVAS_SIZE, CANVAS_SIZE), (1, 64, CONTEXT_SIZE, CONTEXT_SIZE),
                (1, 8, 64), (1, 1, CONTEXT_SIZE, CONTEXT_SIZE),
            )
            for name, value, shape in zip(self.output_names, values, expected_shapes, strict=True):
                if value.shape != shape or value.dtype != np.float32:
                    raise ValueError(f"unexpected Koume {name} tensor for Koruri Gold5")
            valid_q = valid[:, None, ::4, ::4]

            def sigmoid(logits):
                return 1 / (1 + np.exp(-np.clip(logits, -80, 80)))

            pse_two = sigmoid(text_logits).reshape(1, 2, CONTEXT_SIZE, 4, CONTEXT_SIZE, 4).mean(axis=(3, 5))
            context = {
                "lem": lem,
                "page_tokens": page_tokens,
                "pse_prob": pse_two[:, [0, 0, 1, 1, 1, 1]] * valid_q,
                "img_prob": sigmoid(image_logits) * valid_q,
                "matrix": np.linalg.inv(inverse),
            }
        return lines, context


class Recognizer:
    def __init__(self, vertical, horizontal, vocab, tuning):
        self.vocab = read_vocab(vocab)
        self.sessions = {
            "vertical": tuning.create_session(vertical[0], intra_threads=tuning.rec_threads),
            "horizontal": tuning.create_session(horizontal[0], intra_threads=tuning.rec_threads),
        }
        self.model = dict(name="Kibinago", version=f"{vertical[1]}/{horizontal[1]}",
                          backend="onnx_cuda" if tuning.device == "cuda" else "onnx_int8_conv_linear", vertical_onnx_sha256=vertical[1],
                          horizontal_onnx_sha256=horizontal[1])

    def recognize(self, image, lines):
        return self.recognize_pages([(image, lines)])[0]

    def prepare_lines(self, image, lines, page, groups):
        if not lines:
            return
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        for line in lines:
            crop = _rectify(gray, line)
            horizontal = line.direction == "horizontal"
            frames = (crop.shape[1 if horizontal else 0] + 15) // 16
            shape = (64, frames * 16) if horizontal else (frames * 16, 64)
            pixels = np.zeros(shape, np.float32)
            pixels[:crop.shape[0], :crop.shape[1]] = 1 - crop.astype(np.float32) / 255
            groups[line.direction, frames].append((page, line.line_id, pixels))

    def decode_indices(self, direction, frames, pixels):
        logits = self.sessions[direction].run(None, {"x": pixels})[0]
        if logits.shape[-1] != len(self.vocab):
            raise ValueError("recognizer model and vocabulary class counts differ")
        return logits[:, :frames].argmax(axis=-1)

    def recognize_pages(self, pages):
        texts = [{} for _ in pages]
        groups = defaultdict(list)
        for page, (image, lines) in enumerate(pages):
            self.prepare_lines(image, lines, page, groups)

        for (direction, frames), group in sorted(groups.items()):
            for offset in range(0, len(group), 32):
                batch = group[offset:offset + 32]
                pixels = np.stack([pixels for _, _, pixels in batch])[:, None]
                ids = self.decode_indices(direction, frames, pixels)
                for (page, line_id, _), row in zip(batch, ids, strict=True):
                    keep = (row != 0) & (row != np.r_[0, row[:-1]])
                    texts[page][line_id] = ("".join(self.vocab[index] for index in row[keep]), None)
        return texts


def load_stages(directory: Path, tuning: RuntimeTuning, *, order="ndl-xycut"):
    gold5 = order == "koruri"
    files = verify_bundle(directory, gold5=gold5)
    detector = Detector(*files["detector"], tuning, gold5=gold5)
    recognizer = Recognizer(files["recognizer_vertical"], files["recognizer_horizontal"], files["vocab"][0], tuning)
    if gold5:
        from ._order_koruri import KoruriGold5

        reading_order = KoruriGold5(*files[GOLD5_ROLE], tuning)
    else:
        reading_order = NdlXYCut()
    return detector, recognizer, reading_order
