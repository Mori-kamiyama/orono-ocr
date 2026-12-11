"""Compatibility tests for Koruri reading-order metadata across Gold107+O7 and old Gold5 weights."""
from types import SimpleNamespace

import pytest

from orono_ocr import cli
from orono_ocr._order_koruri import KoruriGold5


class _FakeTensorInfo:
    def __init__(self, name: str):
        self.name = name


class _FakeSession:
    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [
            _FakeTensorInfo(n)
            for n in (
                "line_geo", "pair_geo", "cand_idx", "head_ids", "tail_ids", "head_cls", "tail_cls",
                "text_meta", "centers", "starts", "ends", "u", "normal", "length", "thickness",
                "page_wh", "lem", "pse_prob", "img_prob", "page_tokens",
            )
        ]

    def get_outputs(self):
        return [_FakeTensorInfo("next_logits"), _FakeTensorInfo("prev_logits")]


class _FakeTuning:
    det_threads = 1

    def onnx_session_options(self, intra_threads: int):
        return SimpleNamespace(intra_threads=intra_threads)


@pytest.mark.parametrize(
    "sha",
    [
        "43fda8878016c4644df337a7f1f71ce2cb74b92b3fb7e9e471f4d8965efc59ce",  # Gold107+O7 RC
        "4831fce543b8fe15ef1f3601f921844a6c4df50e6845a30f228b5e554c01ad9b",  # Old Gold5 baseline
    ],
)
def test_koruri_model_metadata_uses_neutral_name_and_exact_sha(monkeypatch, tmp_path, sha):
    monkeypatch.setattr("orono_ocr._order_koruri.ort.InferenceSession", _FakeSession)
    stage = KoruriGold5(tmp_path / "order.onnx", sha, _FakeTuning())
    assert stage.model["name"] == "Koruri"
    assert "Gold5" not in stage.model["name"]
    assert stage.model["version"] == sha
    assert stage.model["onnx_sha256"] == sha
    assert stage.model["backend"] == "onnx_fp32"


def test_cli_default_order_remains_ndl_xycut():
    args = cli.build_parser().parse_args(["page.png"])
    assert args.order == "ndl-xycut"
    help_text = cli.build_parser().format_help()
    assert "Gold5" not in help_text
