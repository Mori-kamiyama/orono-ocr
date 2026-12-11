# Orono OCR

日本語の縦書き・横書きが混在する紙面から、各行の本文、4点座標、読み順を取り出すOCRです。
小型の3モデル（検出 Koume、認識 Kibinago、読み順 Koruri）と、規則ベースの読み順（NDLOCR-Lite ブロック XY-cut）で動きます。

## 中身

| フォルダ | 内容 |
|---|---|
| `packages/orono-ocr` | Python ランタイムとCLI（ONNX Runtime、CPU / CUDA） |
| `packages/orono-ocr-web` | ブラウザ・Node.js 用ランタイム `@orono-ocr/web`（ONNX Runtime Web） |
| `packages/orono-ocr-cli` | Node.js CLI `@orono-ocr/cli`（ONNX Runtime Node、CPU / CUDA） |
| `turbo` | PyTorch/CUDA の超高速モード（研究用、GPUで一括処理） |

使い方は各フォルダの README を参照してください。

## モデル

重みは Hugging Face で配布します。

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
