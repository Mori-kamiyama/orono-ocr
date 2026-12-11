"""CLI wiring and edge-case tests with stub OCR stages (no model weights needed)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PIL import Image

import orono_ocr
from orono_ocr import cli
from orono_ocr._input import read_pages
from orono_ocr.runtime import RuntimeTuning



class _Det:
    model = {"name": "stub-det", "version": "0"}

    def detect(self, image):
        if image.width < 8 or image.height < 8:
            return [], None
        w, h = image.width, image.height
        line = SimpleNamespace(
            line_id="a", quad=[(0, 0), (w * 0.5, 0), (w * 0.5, h), (0, h)], direction="vertical", score=0.9
        )
        line2 = SimpleNamespace(
            line_id="b", quad=[(w * 0.5, 0), (w, 0), (w, h), (w * 0.5, h)], direction="vertical", score=0.8
        )
        return [line, line2], None


class _Rec:
    model = {"name": "stub-rec", "version": "0"}

    def recognize(self, image, lines):
        return {line.line_id: (f"行{line.line_id}", None) for line in lines}


class _Order:
    model = {"name": "stub-order", "version": "0"}

    def order(self, image, lines, texts, context):
        return ["b", "a"]


@pytest.fixture
def stub_backend(monkeypatch):
    monkeypatch.setattr(orono_ocr.Orono, "_get_stages", lambda self: (_Det(), _Rec(), _Order()))


def _png(tmp_path, size, name="page.png"):
    path = tmp_path / name
    Image.new("RGB", size, "white").save(path)
    return path


@pytest.mark.parametrize("fmt", cli.FORMATS)
def test_every_format_writes_output(tmp_path, stub_backend, fmt):
    if fmt == "pdf":
        pytest.importorskip("pymupdf")
    page = _png(tmp_path, (300, 400))
    out = tmp_path / f"out.{fmt}"
    assert cli.main([str(page), "--format", fmt, "-o", str(out)]) == 0
    data = out.read_bytes()
    assert data
    if fmt == "json":
        doc = json.loads(data)
        assert doc["orono_version"] == "1.0"
        assert [line["text"] for line in doc["lines"]] == ["行b", "行a"]
    if fmt == "text":
        assert data.decode().splitlines()[:2] == ["行b", "行a"]
    if fmt == "pdf":
        assert data.startswith(b"%PDF")


@pytest.mark.parametrize("size", [(1, 1), (4000, 3), (3, 4000), (6000, 40)])
def test_tiny_and_extreme_aspect_pages(tmp_path, stub_backend, size, capsys):
    page = _png(tmp_path, size)
    assert cli.main([str(page), "--format", "json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["pages"][0]["width"] == size[0] and doc["pages"][0]["height"] == size[1]


def test_blank_page_yields_empty_text(tmp_path, stub_backend, capsys):
    page = _png(tmp_path, (4, 4))
    assert cli.main([str(page), "--format", "text"]) == 0
    assert capsys.readouterr().out.strip() == ""


def test_multiple_inputs_are_page_separated(tmp_path, stub_backend, capsys):
    a, b = _png(tmp_path, (300, 400), "a.png"), _png(tmp_path, (300, 400), "b.png")
    assert cli.main([str(a), str(b), "--format", "json"]) == 0
    docs = json.loads(capsys.readouterr().out)
    assert [d["doc_id"] for d in docs] == ["a.png", "b.png"]
    assert len(docs) == 2


def test_missing_corrupt_and_oversized_inputs_exit_1(tmp_path, stub_backend, capsys):
    assert cli.main([str(tmp_path / "nope.png")]) == 1
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert cli.main([str(bad)]) == 1
    huge = _png(tmp_path, (8000, 6000), "huge.png")
    assert cli.main([str(huge)]) == 1
    err = capsys.readouterr().err
    assert err.count("orono-ocr:") == 3


def test_argument_validation(tmp_path):
    page = _png(tmp_path, (10, 10))
    for argv in (
        [str(page), "--format", "pdf"],
        [str(page), "--pdf-dpi", "0"],
        [str(page), "--det-threads", "0"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2


def test_unsupported_models_and_order(tmp_path):
    page = _png(tmp_path, (10, 10))
    for option in (["--size", "large"], ["--order", "shigi"]):
        with pytest.raises(SystemExit) as exc:
            cli.main([str(page), *option])
        assert exc.value.code == 2


def test_missing_manifest_reports_bundle_contract(tmp_path, capsys):
    page = _png(tmp_path, (10, 10))
    assert cli.main([str(page), "--models-dir", str(tmp_path)]) == 1
    assert "manifest.json" in capsys.readouterr().err


def test_runtime_tuning_threads():
    tuning = RuntimeTuning(det_threads=2, rec_threads=4)
    assert tuning.engine_threads == 4
    assert tuning.onnx_session_options(intra_threads=tuning.det_threads).intra_op_num_threads == 2
    assert tuning.onnx_session_options(intra_threads=tuning.rec_threads).intra_op_num_threads == 4
    with pytest.raises(ValueError):
        RuntimeTuning(rec_threads=0)


def test_spinning_is_per_session():
    quiet = RuntimeTuning().onnx_session_options(intra_threads=3)
    spin = RuntimeTuning(allow_spinning=True).onnx_session_options(intra_threads=3)
    single = RuntimeTuning(allow_spinning=True).onnx_session_options(intra_threads=1)
    option = "session.intra_op.allow_spinning"
    assert quiet.get_session_config_entry(option) == "0"
    assert spin.get_session_config_entry(option) == "1"
    assert single.get_session_config_entry(option) == "0"


def test_json_api_export(tmp_path, stub_backend):
    document = orono_ocr.Orono().read(_png(tmp_path, (20, 30)))
    assert json.loads(orono_ocr.export_document(document, "json")) == document


def test_transparent_image_composites_on_white():
    page = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    page.putpixel((1, 0), (1, 2, 3, 255))
    image, = read_pages(page, 144)
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert image.getpixel((1, 0)) == (1, 2, 3)
