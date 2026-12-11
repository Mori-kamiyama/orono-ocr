"""Stage the verified Tiny assets in a new directory for local use."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from orono_ocr._models import FILES, read_vocab, sha256_file

CACHE = Path.home() / ".cache/orono-cpu-bench"
RECIPE_RUN = "b5663fe8-b39d-43e4-a270-44e6dcc90b79"
BROWSER_VOCAB = Path(__file__).resolve().parents[2] / "orono-ocr-web/assets/vocab.json"
EXPECTED = {
    "detector": "a4ff316e1589d714961e9cab3c95c884ecc2a5765f5fad72c517ceaf92b6750e",
    "recognizer_vertical": "fbfe4b4e2830350772d9c169083cddb530f8343672651c5fde6d7fea45d0ef94",
    "recognizer_horizontal": "f64c19aed6794bbdde06f903adea7f34d7ea82177d957d68275e6237f7ae7cb6",
    "vocab": "14e1a00790f8665b46f05ed118340a22baa266490b63f48f75a1d9f311c4815e",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the bundle")
    parser.add_argument("--cache-root", type=Path, default=CACHE)
    parser.add_argument("--recipes", type=Path, help="Override the cached detector recipes.json")
    parser.add_argument("--vocab", type=Path, default=BROWSER_VOCAB,
                        help="CTC vocabulary JSON, defaults to the verified browser export")
    args = parser.parse_args()
    output = args.output.expanduser()
    cache = args.cache_root.expanduser()
    recipes = (args.recipes or cache / "runs" / RECIPE_RUN / "recipes.json").expanduser()
    if output.exists() or output.is_symlink():
        parser.error(f"output already exists: {output}")
    try:
        raw_path = Path(json.loads(recipes.read_text(encoding="utf-8"))["recipes"]["onnx_int8_light"]["path"])
        detector = raw_path if raw_path.is_absolute() else recipes.parent / raw_path
        onnx = cache / "cache/onnx"
        if not detector.is_file():
            detector = onnx / "koume_mixed" / raw_path.name
        sources = {
            "detector": detector,
            "recognizer_vertical": onnx / "kibinago.vertical.conv_linear.onnx",
            "recognizer_horizontal": onnx / "kibinago.horizontal.conv_linear.onnx",
            "vocab": args.vocab.expanduser(),
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".orono-stage-") as temp:
            staged = Path(temp) / "bundle"
            staged.mkdir()
            entries = []
            for role, filename in FILES.items():
                shutil.copyfile(sources[role], staged / filename)
                digest = sha256_file(staged / filename)
                if digest != EXPECTED[role]:
                    raise ValueError(f"unexpected SHA-256 for {sources[role]}")
                entries.append(dict(path=filename, sha256=digest, role=role))
            read_vocab(staged / FILES["vocab"])
            (staged / "manifest.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
            staged.rename(output)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"stage_hf_models: {exc}\n")
    print(f"Staged {len(entries)} verified assets in {output}")


if __name__ == "__main__":
    main()
