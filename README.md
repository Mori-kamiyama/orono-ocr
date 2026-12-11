<p align="left">
  <img src="assets/orono-logo-horizontal.svg" alt="Orono — Japanese OCR model" width="340" />
</p>

# Orono OCR

日本語の縦書き・横書きが混在する紙面から、各行の本文、4点座標、読み順を取り出す軽量 OCR です。
小型の3モデル（行検出 `orono-det`、行認識 `orono-rec`、読み順 `orono-order`）と、規則ベースの読み順（NDLOCR-Lite ブロック XY-cut）で動きます。

- **ライブデモ（ブラウザ内 WASM・サーバー送信なし）**: [Hugging Face Space (`Mori-kamiyama/orono-tiny-demo`)](https://huggingface.co/spaces/Mori-kamiyama/orono-tiny-demo)
- **モデル重み（MIT）**: [Hugging Face (`Mori-kamiyama/orono-tiny`)](https://huggingface.co/Mori-kamiyama/orono-tiny)

## 構成とベンチマーク

![Orono Tiny 3段階パイプライン構成](assets/fig-03-pipeline-architecture.svg)

![VJRODa 61頁の処理速度と全文CERの比較](assets/fig-01-speed-vs-accuracy.svg)

![VJRODa 61頁の1000頁あたりコストと全文CERの比較](assets/fig-02-cost-vs-accuracy.svg)

## 中身

| フォルダ | 内容 |
|---|---|
| `packages/orono-ocr` | Python ランタイムとCLI（ONNX Runtime、CPU / CUDA） |
| `packages/orono-ocr-web` | ブラウザ・Node.js 用ランタイム `@orono-ocr/web`（ONNX Runtime Web） |
| `packages/orono-ocr-cli` | Node.js CLI `@orono-ocr/cli`（ONNX Runtime Node、CPU / CUDA） |
| `turbo` | PyTorch/CUDA の超高速モード（研究用、GPUで一括処理） |
| `hf-space` | Hugging Face Static Space 用ブラウザ内 WASM デモ |
| `assets` | ロゴ・ベンチマーク・構成図のベクター SVG |

使い方は各フォルダの README を参照してください。

## モデル

重みは [Hugging Face (`Mori-kamiyama/orono-tiny`)](https://huggingface.co/Mori-kamiyama/orono-tiny) で MIT License のもと配布しています。

- INT8 ONNX（検出・認識）とFP32 ONNX（Koruri）：上記のランタイム用
- FP32 PyTorch（safetensors）：`turbo` 用、量子化前の重み

各ファイルのSHA-256と、元のチェックポイント・学習runの対応は、配布物の `weights-manifest.json` にあります。
PyTorchのINT8重みはありません。量子化後のモデルはINT8 ONNXです。

## npm の 0.1.0-rc.1 / 0.1.0-rc.2 との関係

npm で公開済みの `@orono-ocr/web`・`@orono-ocr/cli` 0.1.0-rc.1 は、このリポジトリの最初のコミット（Apache-2.0）と同じソースです。
以降のコミットでコードのライセンスを MIT に統一し、CUDA/バッチ対応（`--device cuda`、`--batch-size`）と NOTICE の更新を含む `0.1.0-rc.2`（Python は `0.1.0rc2`）へ更新しました。

## ライセンス

コードは MIT License です（`LICENSE`）。
第三者のコード、初期重み、学習データの帰属は `NOTICE` にあります。
