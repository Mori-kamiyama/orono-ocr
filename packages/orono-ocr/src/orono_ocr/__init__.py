"""Public Python API for orono-ocr."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, islice
from pathlib import Path

from PIL import Image

from ._document import build_document
from ._export import export_document
from ._input import read_pages
from .runtime import HF_REPOS, RuntimeTuning, resolve_models_dir

__version__ = "0.1.0rc2"
READING_ORDERS = ("ndl-xycut", "koruri")
__all__ = ["HF_REPOS", "Orono", "RuntimeTuning", "export_document", "resolve_models_dir"]


class Orono:
    """Read Japanese vertical and horizontal text from images and PDFs."""

    def __init__(
        self,
        size: str = "tiny",
        *,
        order: str = "ndl-xycut",
        models_dir: str | Path | None = None,
        tuning: RuntimeTuning | None = None,
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        if size not in HF_REPOS:
            raise ValueError(f"unsupported size {size!r}; choose 'tiny'")
        if order not in READING_ORDERS:
            raise ValueError(f"unsupported reading order {order!r}; choose 'ndl-xycut' or 'koruri'")
        self.size = size
        self.order = order
        self.models_dir = models_dir
        if batch_size is not None and (type(batch_size) is not int or not 1 <= batch_size <= 64):
            raise ValueError("batch_size must be an integer from 1 to 64")
        if device is not None and tuning is not None and device != tuning.device:
            raise ValueError("device and tuning.device must agree")
        self.tuning = tuning or RuntimeTuning(device="cpu" if device is None else device)
        self.batch_size = batch_size
        self._stages = None

    def _get_stages(self):
        if self._stages is None:
            from ._pipeline import load_stages

            directory = resolve_models_dir(self.size, self.models_dir)
            self._stages = load_stages(directory, self.tuning, order=self.order)
        return self._stages

    def _read_pages(self, images, doc_id):
        pages = self._infer_pages(((0, doc_id, number), image) for number, image in enumerate(images))
        return self._document(doc_id, [page for _, page in pages])

    def _infer_pages(self, items):
        detector, recognizer, reading_order = self._get_stages()

        def detect(item):
            key, image = item
            lines, context = detector.detect(image)
            return key, image, lines, context

        def finish(detected, predictions):
            key, image, lines, context = detected
            number = key[2]
            by_id = {line.line_id: line for line in lines}
            texts = {line_id: prediction[0] for line_id, prediction in predictions.items()}
            order = reading_order.order(image, lines, texts, context) if lines else []
            rows = []
            for line_id in order:
                line = by_id[line_id]
                text, confidence = predictions[line_id]
                row = {
                    "id": f"{number}:{line_id}",
                    "quad": [[float(x), float(y)] for x, y in line.quad],
                    "orientation": line.direction,
                    "text": text,
                    "confidence": confidence,
                }
                if line.score is not None:
                    row["detection_score"] = float(line.score)
                rows.append(row)
            return key, {"page": number, "width": image.width, "height": image.height, "lines": rows}

        if self.batch_size is None:
            for item in items:
                detected = detect(item)
                _, image, lines, _ = detected
                yield finish(detected, recognizer.recognize(image, lines) if lines else {})
            return

        # Decode and detect on one worker while the caller recognizes and orders
        # the previous pages. Bound outstanding work even for long PDFs.
        items = iter(items)
        end = object()

        def next_detection():
            item = next(items, end)
            return end if item is end else detect(item)

        def prepared(executor):
            pending = deque(executor.submit(next_detection) for _ in range(2))
            while pending:
                detected = pending.popleft().result()
                if detected is end:
                    return
                pending.append(executor.submit(next_detection))
                yield detected

        with ThreadPoolExecutor(max_workers=1) as executor:
            stream = prepared(executor)
            while detected := list(islice(stream, self.batch_size)):
                inputs = [(image, lines) for _, image, lines, _ in detected]
                predictions = self._recognize_batch(recognizer, inputs)
                for page, text in zip(detected, predictions, strict=True):
                    yield finish(page, text)

    def _recognize_batch(self, recognizer, inputs):
        if self.tuning.device == "cuda":
            # Preserve the same recognition tensor shapes as single-page mode.
            return [recognizer.recognize(image, lines) for image, lines in inputs]
        return recognizer.recognize_pages(inputs)

    def _document(self, doc_id, pages):
        detector, recognizer, reading_order = self._get_stages()
        return build_document(doc_id, pages, {
            "detector": dict(detector.model),
            "recognizer": dict(recognizer.model),
            "reading_order": dict(reading_order.model),
        })

    def read(self, source: str | Path | Image.Image, *, doc_id: str | None = None, pdf_dpi: int = 144) -> dict:
        """Return canonical JSON-compatible data, with coordinates in displayed raster pixels."""
        if type(pdf_dpi) is not int or pdf_dpi <= 0:
            raise ValueError("pdf_dpi must be a positive integer")
        if not isinstance(source, Image.Image):
            source = Path(source)
        if doc_id is None:
            doc_id = source.name if isinstance(source, Path) else "image"
        return self._read_pages(read_pages(source, pdf_dpi), doc_id)

    def read_batch(self, sources: Iterable[str | Path | Image.Image], *, pdf_dpi: int = 144) -> Iterator[dict]:
        """Yield one document per input in caller order, reusing model sessions."""
        if self.batch_size is None:
            for source in sources:
                yield self.read(source, pdf_dpi=pdf_dpi)
            return
        if type(pdf_dpi) is not int or pdf_dpi <= 0:
            raise ValueError("pdf_dpi must be a positive integer")

        def items():
            for index, source in enumerate(sources):
                if not isinstance(source, Image.Image):
                    source = Path(source)
                doc_id = source.name if isinstance(source, Path) else "image"
                for number, image in enumerate(read_pages(source, pdf_dpi)):
                    yield (index, doc_id, number), image

        for (_, doc_id), group in groupby(self._infer_pages(items()), key=lambda entry: entry[0][:2]):
            yield self._document(doc_id, [page for _, page in group])
