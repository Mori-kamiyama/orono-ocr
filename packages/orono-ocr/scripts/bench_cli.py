"""Rough in-process pages/s of the orono-ocr API (2 warmup + 10 timed pages).

Times image decode through canonical JSON dict construction (``Orono.read``); JSON
serialisation, file writes and the other export formats are outside the timed span.

    python scripts/bench_cli.py --threads 3 [--pages-dir DIR]
"""

import argparse
import json
from pathlib import Path
import time

from orono_ocr import Orono, RuntimeTuning

WARMUP, TIMED = 2, 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--pages-dir", type=Path,
        default=Path.home() / ".cache/orono-cpu-bench/cache/koume-pages-v1",
        help="directory of .jpg pages; the first 12 in name order are used",
    )
    args = parser.parse_args()
    pages = sorted(args.pages_dir.expanduser().glob("*.jpg"))[: WARMUP + TIMED]
    if len(pages) < WARMUP + TIMED:
        parser.error(f"need {WARMUP + TIMED} .jpg pages in {args.pages_dir}, found {len(pages)}")

    ocr = Orono(tuning=RuntimeTuning(det_threads=args.threads, rec_threads=args.threads))
    for page in pages[:WARMUP]:
        ocr.read(page)
    start, lines = time.perf_counter(), 0
    for page in pages[WARMUP:]:
        lines += len(ocr.read(page)["lines"])
    sec = time.perf_counter() - start
    print(json.dumps({"threads": args.threads, "pages": TIMED, "lines": lines,
                      "sec": round(sec, 2), "pages_per_sec": round(TIMED / sec, 3)}))


if __name__ == "__main__":
    main()
