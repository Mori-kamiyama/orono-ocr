"""Public Python API for orono-ocr."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from PIL import Image

from ._document import build_document
from ._export import export_document
from ._input import read_pages
from .runtime import HF_REPOS, RuntimeTuning, resolve_models_dir

__version__ = "0.1.0rc1"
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
    ) -> None:
        if size not in HF_REPOS:
            raise ValueError(f"unsupported size {size!r}; choose 'tiny'")
        if order not in READING_ORDERS:
            raise ValueError(f"unsupported reading order {order!r}; choose 'ndl-xycut' or 'koruri'")
        self.size = size
        self.order = order
        self.models_dir = models_dir
        self.tuning = tuning or RuntimeTuning()
        self._stages = None

    def _get_stages(self):
        if self._stages is None:
            from ._pipeline import load_stages

            directory = resolve_models_dir(self.size, self.models_dir)
            self._stages = load_stages(directory, self.tuning, order=self.order)
        return self._stages

    def _read_pages(self, images, doc_id):
        detector, recognizer, reading_order = self._get_stages()
        pages = []
        for number, image in enumerate(images):
            lines, context = detector.detect(image)
            rows = []
            if lines:
                by_id = {line.line_id: line for line in lines}
                predictions = recognizer.recognize(image, lines)
                texts = {line_id: prediction[0] for line_id, prediction in predictions.items()}
                order = reading_order.order(image, lines, texts, context)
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
            pages.append({"page": number, "width": image.width, "height": image.height, "lines": rows})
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
        for source in sources:
            yield self.read(source, pdf_dpi=pdf_dpi)
