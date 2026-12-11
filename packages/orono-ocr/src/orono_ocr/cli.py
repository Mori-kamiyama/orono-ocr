"""Command-line interface for orono-ocr (`orono-ocr page.png --format text`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import READING_ORDERS, Orono, RuntimeTuning, __version__, export_document
from ._input import read_pages


FORMATS = ("json", "text", "markdown", "hocr", "alto", "pdf")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="orono-ocr",
        description="Fast Japanese vertical & horizontal page OCR with reading order.",
    )
    p.add_argument("inputs", nargs="+", help="Input image or PDF paths")
    p.add_argument("--size", choices=("tiny",), default="tiny", help="Model size (default: tiny)")
    p.add_argument(
        "--order",
        choices=READING_ORDERS,
        default="ndl-xycut",
        help="Reading order backend (default: ndl-xycut; koruri uses the optional Koruri ONNX asset)",
    )
    p.add_argument("--format", dest="fmt", choices=FORMATS, default="json", help="Output format (default: json)")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output file path (default: stdout)")
    p.add_argument("--models-dir", type=Path, default=None, help="Local Tiny model bundle containing manifest.json")
    p.add_argument("--pdf-dpi", type=int, default=144, help="PDF rasterization DPI (default: 144)")
    p.add_argument("--det-threads", type=int, default=3, help="Detector ONNX intra-op threads (default: 3)")
    p.add_argument("--rec-threads", type=int, default=3, help="Recognizer ONNX intra-op threads (default: 3)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="ONNX Runtime execution device")
    p.add_argument("--batch-size", type=int, help="Prefetch pages and group line inference (1–64)")
    p.add_argument("--allow-spinning", action="store_true", help="Keep ONNX Runtime thread spinning enabled")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pdf_dpi <= 0:
        parser.error("--pdf-dpi must be a positive integer")
    if args.fmt == "pdf" and args.output is None:
        parser.error("--format pdf requires -o/--output PATH")

    try:
        tuning = RuntimeTuning(
            device=args.device,
            det_threads=args.det_threads,
            rec_threads=args.rec_threads,
            allow_spinning=args.allow_spinning,
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        ocr = Orono(size=args.size, order=args.order, models_dir=args.models_dir, tuning=tuning, batch_size=args.batch_size)
        if args.fmt == "pdf":
            if len(args.inputs) != 1:
                raise ValueError("--format pdf currently supports a single input file at a time")
            source = Path(args.inputs[0])
            images = list(read_pages(source, args.pdf_dpi))
            doc = ocr._read_pages(images, source.name)
            payload: str | bytes = export_document(doc, "pdf", images=images)
        elif args.fmt == "json":
            docs = list(ocr.read_batch(args.inputs, pdf_dpi=args.pdf_dpi))
            payload = json.dumps(
                docs[0] if len(docs) == 1 else docs,
                ensure_ascii=False,
                allow_nan=False,
            )
        else:
            docs = ocr.read_batch(args.inputs, pdf_dpi=args.pdf_dpi)
            rendered = [export_document(doc, args.fmt) for doc in docs]
            payload = "\n\f\n".join(rendered)

        if args.output is not None:
            if isinstance(payload, bytes):
                args.output.write_bytes(payload)
            else:
                args.output.write_text(payload + "\n", encoding="utf-8")
        else:
            assert isinstance(payload, str)
            print(payload)
        return 0
    except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"orono-ocr: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
