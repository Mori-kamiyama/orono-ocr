"""ONNX session tuning and model bundle discovery."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

HF_REPOS = {"tiny": "Mori-kamiyama/orono-tiny"}


@dataclass(frozen=True)
class RuntimeTuning:
    """ONNX Runtime settings for each OCR stage."""

    det_threads: int = 3
    rec_threads: int = 3
    allow_spinning: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        for name in ("det_threads", "rec_threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def engine_threads(self) -> int:
        return max(self.det_threads, self.rec_threads)

    def onnx_session_options(self, *, intra_threads: int) -> Any:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        spinning = "1" if intra_threads > 1 and self.allow_spinning else "0"
        opts.add_session_config_entry("session.intra_op.allow_spinning", spinning)
        opts.add_session_config_entry("session.inter_op.allow_spinning", spinning)
        return opts


    def create_session(self, path, *, intra_threads: int):
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if self.device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDA EP unavailable. Install onnxruntime-gpu in place of onnxruntime.")
            providers.insert(0, "CUDAExecutionProvider")
        options = self.onnx_session_options(intra_threads=intra_threads)
        session = ort.InferenceSession(str(path), options, providers=providers)
        if self.device == "cuda":
            if session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError(f"CUDA EP could not initialize for {Path(path).name}")
            session.disable_fallback()
        return session


def resolve_models_dir(size: str, models_dir: str | Path | None = None) -> Path:
    """Find a prepared Tiny bundle, with explicit paths taking precedence."""
    if size not in HF_REPOS:
        raise ValueError(f"unsupported size {size!r}; choose 'tiny'")
    selected = models_dir if models_dir is not None else os.environ.get("ORONO_MODELS_DIR")
    if selected is not None:
        path = Path(selected).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"models directory does not exist: {path}")
        return path
    local_cache = Path.home() / ".cache/orono-cpu-bench/models"
    for candidate in (local_cache / "orono-tiny", local_cache):
        if (candidate / "manifest.json").is_file():
            return candidate

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    repo = HF_REPOS[size]
    try:
        return Path(snapshot_download(repo_id=repo, allow_patterns=["manifest.json", "*.onnx", "*.json"]))
    except (HfHubHTTPError, LocalEntryNotFoundError, OSError) as exc:
        raise RuntimeError(
            f"Cannot download the Tiny model bundle from {repo}. The repository is private "
            "and requires an authorized Hugging Face login. You can also set "
            "--models-dir or ORONO_MODELS_DIR to a prepared local bundle."
        ) from exc
