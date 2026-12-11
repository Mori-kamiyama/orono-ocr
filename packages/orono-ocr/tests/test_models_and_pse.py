import json

import numpy as np
import pytest

from orono_ocr._models import FILES, sha256_file, verify_bundle
from orono_ocr._pse import expand_labels
from orono_ocr.runtime import resolve_models_dir


def test_manifest_checks_hashes_before_loading(tmp_path):
    entries = []
    for role, filename in FILES.items():
        path = tmp_path / filename
        path.write_text(role)
        entries.append(dict(role=role, path=filename, sha256=sha256_file(path)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    assert set(verify_bundle(tmp_path)) == set(FILES)
    (tmp_path / "vocab.json").write_text("corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle(tmp_path)
    entries[0]["path"] = "../detector.onnx"
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="invalid or duplicate model path"):
        verify_bundle(tmp_path)


def test_model_discovery_precedence(tmp_path, monkeypatch):
    explicit = tmp_path / "explicit"
    env = tmp_path / "env"
    cached = tmp_path / ".cache/orono-cpu-bench/models/orono-tiny"
    for directory in (explicit, env, cached):
        directory.mkdir(parents=True)
    (cached / "manifest.json").touch()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ORONO_MODELS_DIR", str(env))
    assert resolve_models_dir("tiny", explicit) == explicit
    assert resolve_models_dir("tiny") == env
    monkeypatch.delenv("ORONO_MODELS_DIR")
    assert resolve_models_dir("tiny") == cached


def test_pse_preserves_fifo_ties_and_discards_small_cores():
    kernels = np.ones((2, 4, 9), np.uint8)
    kernels[1] = 0
    kernels[1, 1:3, 1] = 1
    kernels[1, 1:3, 7] = 1
    kernels[1, 0, 5] = 1  # isolated seed below min_area
    labels, _ = expand_labels(kernels, min_area=2)
    left, right = labels[1, 1], labels[1, 7]
    assert left != right and left and right
    np.testing.assert_array_equal(labels, np.tile([left] * 5 + [right] * 4, (4, 1)))


def test_gold5_manifest_role_is_opt_in(tmp_path):
    import json

    from orono_ocr._models import FILES, GOLD5_ROLE, sha256_file, verify_bundle

    entries = []
    for role, name in FILES.items():
        path = tmp_path / name
        path.write_text(role)
        entries.append(dict(role=role, path=name, sha256=sha256_file(path)))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match=GOLD5_ROLE):
        verify_bundle(tmp_path, gold5=True)

    order_path = tmp_path / "order.onnx"
    order_path.write_text("model")
    sha = sha256_file(order_path)
    entries.append(dict(role=GOLD5_ROLE, path=order_path.name, sha256=sha))
    manifest.write_text(json.dumps(entries))
    order_path.write_text("corrupt")
    assert GOLD5_ROLE not in verify_bundle(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle(tmp_path, gold5=True)
    order_path.write_text("model")
    assert verify_bundle(tmp_path, gold5=True)[GOLD5_ROLE] == (order_path, sha)
