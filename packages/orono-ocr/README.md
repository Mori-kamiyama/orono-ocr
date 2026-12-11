# orono-ocr

日本語の縦書き・横書きが混在する紙面から、各行の本文、回転を含む4点座標、読み順を抽出します。TinyはCPUのONNX Runtimeで動作し、読み順にはNDLOCR-LiteのブロックXY-cutを使います。

## インストールとCLI

PyPI公開後はPython 3.11以上で利用できます。

```sh
uvx orono-ocr page.png
uvx orono-ocr --models-dir ./tiny-models page.png --format text
pip install orono-ocr
orono-ocr page.png --format alto -o page.xml
```

公開前のwheelでも同じCLIを試せます。

```sh
uvx --from ./orono_ocr-0.1.0rc1-py3-none-any.whl orono-ocr --models-dir ./tiny-models page.png
```

出力形式は `json`（既定）、`text`、`markdown`、`hocr`、`alto`、`pdf` です。PDF入力と検索可能PDFの出力には `pdf` extraをインストールしてください。

```sh
pip install 'orono-ocr[pdf]'
orono-ocr book.pdf --format markdown -o book.md
orono-ocr book.pdf --format pdf -o searchable.pdf
```

検出・認識のONNXスレッド数は `--det-threads` と `--rec-threads` で個別に指定できます（各3が既定）。
行画像の補間と認識結果の再現性のため、OpenCVは4.11系を使用します。

## モデルの取得

モデルは別配布です。探索順は `--models-dir`、`ORONO_MODELS_DIR`、ローカルキャッシュ内のTinyバンドル、Hugging Faceの `Mori-kamiyama/orono-tiny` です。Hugging Faceのリポジトリは現在非公開で、取得にはアクセス権のあるアカウントでログインしてください。

モデルバンドルは、検出ONNX、縦・横それぞれの認識ONNX、CTC語彙 `vocab.json`、`manifest.json` を含むディレクトリです。マニフェストは `path`、`sha256`、`role` を持つオブジェクトの配列です。必須の役割は `detector`、`recognizer_vertical`、`recognizer_horizontal`、`vocab` です。ロード時に各ファイルのSHA-256を照合します。

開発用のモデルキャッシュがある場合は、このパッケージのディレクトリでバンドルを作れます。下記の出力先を指定するとCLIが自動で見つけます。

```sh
uv run python scripts/stage_hf_models.py ~/.cache/orono-cpu-bench/models/orono-tiny
```

## Python API

入力は画像ファイルのパス、Pillow画像、またはPDFのパスです。座標は画像の向き補正後のピクセル単位です。

```python
from orono_ocr import Orono, export_document

ocr = Orono(models_dir="./tiny-models")
document = ocr.read("page.png")
print(export_document(document, "text"))
```

### Optional Koruri Reading Order

NDL block XY-cut remains the default. Supply a Tiny manifest that includes
the optional `order_koruri` FP32 ONNX asset and select `koruri`.

```sh
orono-ocr page.png --models-dir ./models --order koruri
```

```python
from orono_ocr import Orono

doc = Orono(models_dir="./models", order="koruri").read("page.png")
```

The selected asset is checked against the SHA-256 in the manifest. It uses
the fused Koume detector's visual context. The result records the learned
model's SHA-256 in `models.reading_order`. With NDL, the order asset is optional.
