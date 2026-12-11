<p align="left">
  <img src="assets/orono-logo-horizontal.svg" alt="Orono — Japanese OCR model" width="340" />
</p>

# Orono OCR

日本語の縦書き・横書きが混在する紙面から、**各行の本文・回転 4 点座標・読み順**を取り出す軽量 OCR です（合計約 11.6M パラメータ / INT8 約 47 MB・**MIT License**）。

- **ライブデモ（インストール不要・ブラウザ内 WASM 完結・サーバー送信 0 B）**: [Hugging Face Space (`Mori-kamiyama/orono-tiny-demo`)](https://huggingface.co/spaces/Mori-kamiyama/orono-tiny-demo)
- **モデル重み（INT8 ONNX / FP32 safetensors・MIT）**: [Hugging Face (`Mori-kamiyama/orono-tiny`)](https://huggingface.co/Mori-kamiyama/orono-tiny)

---

## クイックスタート（使い方）

モデルは [Hugging Face (`Mori-kamiyama/orono-tiny`)](https://huggingface.co/Mori-kamiyama/orono-tiny) から初回実行時に自動ダウンロード＆SHA-256 検証されます（オフライン運用したい場合は事前に `hf download Mori-kamiyama/orono-tiny --local-dir ./orono-tiny` で取得し、`--models-dir ./orono-tiny` を渡してください）。

### 1. Node.js CLI で画像 1 枚から試す（Node.js 20.9+）

```bash
# いちばん簡単な実行（既定の読み順: NDL XY-cut、出力: JSON）
npx @orono-ocr/cli@rc page.png

# 学習済み読み順（orono-order）＋ Markdown 出力
npx @orono-ocr/cli@rc page.png --order koruri --format markdown -o page.md

# 複数画像をまとめてテキスト化（CPU スレッド指定）
npx @orono-ocr/cli@rc --order koruri --threads 3 --format text -o book.txt page1.jpg page2.png
```

> **オプション一覧**: `--order ndl-xycut|koruri`（既定 `ndl-xycut`）、`--format json|text|markdown`、`--models-dir DIR`、`--threads N`、`--device cpu|cuda`、`--batch-size 1..64`、`--output FILE`
> ※ PDF 入力は Python 版を使用してください。

### 2. Python CLI & Python API（画像・PDF・検索可能 PDF 対応、Python 3.11+）

リポジトリからそのままインストールして実行できます（PDF 入力・検索可能 PDF 出力には `[pdf]` extra を付けます）。

```bash
git clone https://github.com/Mori-kamiyama/orono-ocr.git
cd orono-ocr

# インストール（PDF 対応込み）
uv pip install './packages/orono-ocr[pdf]'
# または: pip install './packages/orono-ocr[pdf]'

# 画像 → テキスト / JSON
orono-ocr page.png --order koruri --format text

# PDF → Markdown / 検索可能 PDF
orono-ocr book.pdf --order koruri --format markdown -o book.md
orono-ocr book.pdf --order koruri --format pdf -o searchable.pdf
```

**Python コードから呼ぶ例：**

```python
from orono_ocr import Orono, export_document

# 読み順: "ndl-xycut"（既定・重み不要）または "koruri"（orono-order・高精度）
ocr = Orono(order="koruri")
document = ocr.read("book.pdf")  # 画像パス / Pillow Image / PDF パスに対応

print(export_document(document, "markdown"))
# 出力形式: "json" | "text" | "markdown" | "hocr" | "alto" | "pdf"
```

**CUDA GPU で ONNX 版を回す場合（Linux x86-64 / CUDA 13.3）：**

```bash
uv pip uninstall onnxruntime
uv pip install onnxruntime-gpu==1.31.1
orono-ocr --device cuda --batch-size 16 --order koruri pages/*.jpg
```

### 3. ブラウザ内推論（`@orono-ocr/web`・サーバー送信なし）

`onnxruntime-web` と組み合わせて、画像を一切サーバーへ送らずブラウザ上（WASM）だけで OCR できます。

```js
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.mjs";
import { OronoWeb } from "@orono-ocr/web";

const engine = await OronoWeb.create({
  ort,
  order: "koruri", // または "ndl-xycut"
  manifestUrl: "https://huggingface.co/Mori-kamiyama/orono-tiny/resolve/main/manifest.json",
  executionProviders: ["wasm"],
});

// <canvas> から ImageData を渡して推論
const doc = await engine.readImageData(ctx.getImageData(0, 0, canvas.width, canvas.height), {
  docId: "page.png",
});
console.log(doc.lines.map((line) => line.text).join("\n"));
```

完全な動くデモは [`hf-space/index.html`](hf-space/index.html) / [ライブ Space](https://huggingface.co/spaces/Mori-kamiyama/orono-tiny-demo) を参照してください。

### 4. 大量バッチ GPU 超高速モード（`turbo/`・L40S で 17.9〜30.6 頁/秒）

CUDA GPU で数千〜数万ページの画像を一括処理したい場合は、`turbo/`（PyTorch/CUDA モード）を使います。

```bash
# 1. 依存導入と C++ PSE 拡張ビルド
pip install -r turbo/requirements.txt
bash turbo/build_native.sh

# 2. Hugging Face から FP32 safetensors を取得
hf download Mori-kamiyama/orono-tiny --include "pytorch/fp32/*" --local-dir ./orono-tiny

# 3. バッチ推論（NDL XY-cut: 最大 ~30.6 頁/秒 / orono-order: ~17.9 頁/秒 on L40S）
python turbo/orono_turbo.py --weights-dir ./orono-tiny/pytorch/fp32 --batch-size 16 --workers 4 pages/*.jpg -o out/
python turbo/orono_turbo.py --weights-dir ./orono-tiny/pytorch/fp32 --order koruri --batch-size 16 pages/*.jpg -o out/
```

詳細は [`turbo/README.md`](turbo/README.md) を参照してください。

---

## 出力 JSON の形式

すべてのランタイム（Python / Node.js / ブラウザ / turbo）で共通の JSON 形式を出力します。

```json
{
  "schema_version": "0.1",
  "orono_version": "1.0",
  "id": "page.png",
  "lines": [
    {
      "id": "0:line:0000",
      "quad": [[785.2, 149.0], [815.3, 149.0], [815.3, 574.2], [785.2, 574.2]],
      "orientation": "vertical",
      "text": "古い本を開くと窓から風が入る。",
      "page": 0,
      "order": 0
    }
  ]
}
```

---

## アーキテクチャとベンチマーク

行検出（`orono-det`）・行認識（`orono-rec` 縦/横）・読み順（`orono-order` / `NDL XY-cut`）の 3 段階に分離し、検出器のレイアウト特徴マップを読み順段へ再利用しています。

![Orono Tiny 3段階パイプライン構成](assets/fig-03-pipeline-architecture.svg)

### 速度・コスト・精度（VJRODa 61 頁・全 27 モデル比較）

![VJRODa 61頁における全27モデルの処理速度と全文CERの比較](assets/fig-01-speed-vs-accuracy.svg)

![VJRODa 61頁における全27モデルの1000頁あたりコストと全文CERの比較](assets/fig-02-cost-vs-accuracy.svg)

### 得意領域と弱点の境界（Stockmark-OCR 0.8B 等との 3 ベンチマーク比較）

Orono Tiny（11.6M / 47 MB）は **活字・縦書き文書の高速ローカル処理** に特化しています。表・数式の構造化（OmniDocBench-JASyn）や手書き文字（JaWildText）は 0.8B クラスの構造化 VLM が大きくリードしており、これらは次期 `Orono Large` の主要ターゲットです。

![Stockmark-OCR等との3ベンチマーク比較](assets/fig-05-benchmarks-vs-stockmark.svg)

---

## リポジトリ構成

| フォルダ | 内容 |
|---|---|
| [`packages/orono-ocr`](packages/orono-ocr/README.md) | Python ランタイム・CLI（ONNX Runtime、CPU / CUDA、PDF / 検索可能 PDF 対応） |
| [`packages/orono-ocr-web`](packages/orono-ocr-web/README.md) | ブラウザ・Node.js 用コア `@orono-ocr/web`（ONNX Runtime Web） |
| [`packages/orono-ocr-cli`](packages/orono-ocr-cli/README.md) | Node.js CLI `@orono-ocr/cli`（ONNX Runtime Node、CPU / CUDA） |
| [`turbo`](turbo/README.md) | PyTorch / CUDA 大量バッチ超高速モード |
| [`hf-space`](hf-space/README.md) | Hugging Face Static Space 用ブラウザ内 WASM デモ |
| `assets` | ブランドロゴ・ベンチマーク・構成図のベクター SVG |

---

## モデル重みと制限

- 重みは [Hugging Face (`Mori-kamiyama/orono-tiny`)](https://huggingface.co/Mori-kamiyama/orono-tiny) で配布しています（INT8 ONNX＋FP32 PyTorch safetensors、各ファイルの SHA-256 は `manifest.json` / `weights-manifest.json` に収録）。
- 日本語の活字文書向けです。手書き・くずし字・縁取り装飾文字・表のセル構造復元・数式の LaTeX 化は対象外です。

## ライセンス・クレジット・お問い合わせ

- コード・モデル重みともに **MIT License**（[`LICENSE`](LICENSE)）です。
- 第三者のコード（NDLOCR-Lite ブロック XY-cut CC BY 4.0、OpenCV、OpenOCR、RepViT、SegHist）、初期重み、使用したすべての学習データの出典・条件は [`NOTICE`](NOTICE) およびモデル配布物（[Hugging Face `Mori-kamiyama/orono-tiny`](https://huggingface.co/Mori-kamiyama/orono-tiny)）の一覧表・`DATASETS.md` に記載しています。学習データ本体（元 PDF・画像・本文・フォント等）は一切含みません。
- 本プロジェクトは制作者（森川結太）が独自に開発・公開しており、各データ提供元の監修を受けたものではありません。ご質問・お問い合わせは `morikawa.yuta7@gmail.com` までご連絡ください。
