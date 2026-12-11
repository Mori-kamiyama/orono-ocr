"""The shared Orono Tiny model bundle format."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re

FILES = {
    "detector": "koume_int8_light.onnx",
    "recognizer_vertical": "kibinago_v_int8.onnx",
    "recognizer_horizontal": "kibinago_h_int8.onnx",
    "vocab": "vocab.json",
}
CLASS_COUNT = 8708
GOLD5_ROLE = "order_koruri"


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(directory: Path, *, gold5: bool = False) -> dict[str, tuple[Path, str]]:
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"model bundle is missing {manifest}; stage the Tiny assets first")
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{manifest}: expected a list of model files")
    files = {}
    paths = set()
    roles = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{manifest}: expected an object for each model file")
        role, name, sha = (entry.get(key) for key in ("role", "path", "sha256"))
        if not isinstance(role, str) or not role or role in roles:
            raise ValueError(f"{manifest}: invalid or duplicate model role {role!r}")
        if not isinstance(name, str) or "\\" in name or ":" in name or "\x00" in name:
            raise ValueError(f"{manifest}: invalid model path {name!r}")
        relative = PurePosixPath(name)
        if relative.is_absolute() or not relative.parts or ".." in relative.parts or relative in paths:
            raise ValueError(f"{manifest}: invalid or duplicate model path {name!r}")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError(f"{manifest}: invalid SHA-256 for {role!r}")
        paths.add(relative)
        roles.add(role)
        if role == GOLD5_ROLE and not gold5:
            continue
        path = directory.joinpath(*relative.parts)
        if not path.is_file():
            raise FileNotFoundError(f"model bundle is missing {path}")
        if sha256_file(path) != sha:
            raise ValueError(f"SHA-256 mismatch for model asset {path}")
        files[role] = path, sha
    required = set(FILES)
    if gold5:
        required.add(GOLD5_ROLE)
    missing = required - files.keys()
    if missing:
        raise ValueError(f"{manifest}: missing model roles {', '.join(sorted(missing))}")
    return files


def read_vocab(path: Path) -> list[str]:
    vocab = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(vocab, list) or len(vocab) != CLASS_COUNT or vocab[0] != ""
            or any(not isinstance(char, str) or not char for char in vocab[1:])):
        raise ValueError(f"{path}: expected {CLASS_COUNT} CTC entries starting with an empty blank")
    return vocab
