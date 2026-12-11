"""Run both Tiny CLIs on the same verified VJRODa61 pages."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

REPO = Path(__file__).resolve().parents[3]
DATA = Path.home() / ".cache/orono-cpu-bench/vjroda-v1"
MANIFEST_SHA = "8c150c442ee42cb7aff80133ecee43f55461027decdc8dc220d5c0d1f852d4b2"
TEXTS_SHA = "6ea4fe2a70ba573fc0ef4e193b806f358c96368ddebdd1a906c219e965f5be11"


def check_sha(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"benchmark file changed: {path}")


def select_pages(data, limit):
    manifest, texts = data / "manifest.json", data / "rw_data_texts.jsonl"
    check_sha(manifest, MANIFEST_SHA)
    check_sha(texts, TEXTS_SHA)
    ids = {json.loads(line)["id"] for line in texts.read_text(encoding="utf-8").splitlines()}
    pages = [row for row in json.loads(manifest.read_text(encoding="utf-8"))["pages"] if row["id"] in ids]
    if len(pages) != 61:
        raise ValueError(f"expected 61 benchmark pages, found {len(pages)}")
    paths = []
    for row in pages[:limit]:
        path = data / "images" / f"{row['id']}.jpg"
        check_sha(path, row["image_sha256"])
        paths.append(path)
    return paths


def run_cli(command, pages, env):
    start = perf_counter()
    result = subprocess.run([*command, *map(str, pages)], env=env, capture_output=True,
                            text=True, encoding="utf-8")
    elapsed = perf_counter() - start
    if result.returncode:
        raise RuntimeError(f"{command[0]}: {result.stderr.strip()}")
    docs = json.loads(result.stdout)
    if isinstance(docs, dict):
        docs = [docs]
    if [doc["doc_id"] for doc in docs] != [page.name for page in pages]:
        raise ValueError(f"{command[0]} returned unexpected page IDs or order")
    return docs, elapsed


def compare(page, research, package):
    ref, new = research["lines"], package["lines"]
    ref_ids, new_ids = ([line["id"] for line in lines] for lines in (ref, new))
    ref_text, new_text = ([line["text"] for line in lines] for lines in (ref, new))
    by_id = {line["id"]: line for line in new}
    coords = [
        abs(a - b)
        for line in ref if line["id"] in by_id
        for ref_point, new_point in zip(line["quad"], by_id[line["id"]]["quad"], strict=True)
        for a, b in zip(ref_point, new_point, strict=True)
    ]
    return dict(page=page.stem, research_lines=len(ref), package_lines=len(new),
                line_count_equal=len(ref) == len(new),
                text_equal=Counter(ref_text) == Counter(new_text),
                order_equal=ref_ids == new_ids,
                ordered_text_equal=ref_text == new_text,
                quad_count_compared=sum(line_id in by_id for line_id in ref_ids),
                max_coord_diff_px=max(coords, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--research-python", type=Path, required=True,
                        help="Python from the research environment with the onnx extra")
    parser.add_argument("--research-scripts", type=Path, default=REPO / "research/scripts",
                        help="Reference scripts directory, including a compiled PSE library")
    parser.add_argument("--limit", type=int, choices=range(1, 62), default=61, metavar="1..61")
    args = parser.parse_args()
    pages = select_pages(args.data_dir.expanduser().resolve(), args.limit)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(ORONO_ORT_SPIN="0", OPENCV_FOR_THREADS_NUM="1")
    research, research_sec = run_cli(
        [str(args.research_python.expanduser().absolute()), "-m", "orono", "--size", "tiny", "--order", "ndl-xycut"],
        pages, dict(env, PYTHONPATH=str(args.research_scripts.expanduser().resolve())),
    )
    package, package_sec = run_cli(
        [sys.executable, "-m", "orono_ocr.cli", "--size", "tiny", "--order", "ndl-xycut",
         "--models-dir", str(args.models_dir.expanduser().resolve()), "--det-threads", "1", "--rec-threads", "1"],
        pages, env,
    )
    rows = [compare(*triple) for triple in zip(pages, research, package, strict=True)]
    differing = [
        row for row in rows
        if not (row["line_count_equal"] and row["text_equal"] and row["order_equal"]
                and row["ordered_text_equal"] and (row["max_coord_diff_px"] or 0) <= 1)
    ]
    print(json.dumps(dict(
        pages=len(pages),
        timings_include="process startup, model load, image decode, inference and JSON serialization",
        research_seconds=research_sec, package_seconds=package_sec,
        research_pages_per_second=len(pages) / research_sec,
        package_pages_per_second=len(pages) / package_sec,
        line_count_identical_pages=sum(row["line_count_equal"] for row in rows),
        text_identical_pages=sum(row["text_equal"] for row in rows),
        order_identical_pages=sum(row["order_equal"] for row in rows),
        ordered_text_identical_pages=sum(row["ordered_text_equal"] for row in rows),
        max_coord_diff_px=max((row["max_coord_diff_px"] or 0 for row in rows)),
        differing_pages=differing, per_page=rows,
    ), indent=2))
    return int(bool(differing))


if __name__ == "__main__":
    raise SystemExit(main())
