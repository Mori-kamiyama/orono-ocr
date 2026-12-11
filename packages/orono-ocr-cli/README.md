# @orono-ocr/cli

縦書き・横書きの日本語ページ画像を、Node.js 20.9以上のCPU環境でOCRします。出力には読み順と各行の4点座標を含みます。

## 実行

npm公開後に使えるコマンドです。利用できるtinyモデルを手元に用意するか、Hugging Faceのモデルへのアクセス権が必要です。

```sh
pnpm dlx @orono-ocr/cli page.png
npx @orono-ocr/cli page.png
npm install -g @orono-ocr/cli
orono-ocr --threads 3 --format markdown -o pages.md page1.jpg page2.png
```

既定の出力はJSON（1画像ならオブジェクト、複数なら入力順の配列）です。読み順はNDLOCR-Lite block XY-cutです。PDF入力はPython版 `orono-ocr` を使ってください。

## モデル

`--models-dir DIR`、環境変数 `ORONO_MODELS_DIR`、既存の `~/.cache/orono-cpu-bench/models` の順に参照します。モデルが見つからなければHugging Faceの `Mori-kamiyama/orono-tiny` から取得し、SHA-256で検証して `~/.cache/orono-ocr/tiny` に保存します。非公開リポジトリへのアクセスには権限のある `HF_TOKEN` を設定してください。

```sh
npx @orono-ocr/cli --models-dir ./models page.png
```

必要なファイル名と語彙形式は [MANIFEST_FORMAT.md](MANIFEST_FORMAT.md) を参照してください。研究キャッシュの `cache/onnx` にグラフがある場合は、同じキャッシュの `models/vocab.json` を用意すればそのまま利用できます。チェックポイントから語彙を書き出す場合は、Webパッケージの `scripts/export_vocab.py` を参照してください。npm配布物にモデルと語彙は含まれません。検出枠はPython版tinyと同じ回転四辺形です。

## リポジトリ内での確認

```sh
npm ci
npm test
npm pack --dry-run
npm pack
```

同梱するWebコアは隣接パッケージから取り込みます。Webコアを編集してから再梱包するときは `npm ci` でコピーを更新してください。macOSで既存のlibvipsを使うソースビルドが失敗する場合は `SHARP_IGNORE_GLOBAL_LIBVIPS=1 npm ci` で配布済みバイナリを利用できます。

VJRODa61の画像とmanifest付きモデル一式がある場合、`node scripts/parity.mjs --models-dir ./models` でPython単体版との比較を実行します。既定は固定の先頭10ページで、`--count 61` を指定すると全ページを比較します。

### Optional Koruri Reading Order

```sh
orono-ocr page.png --models-dir ./models --order koruri
```

The Tiny manifest must list the Koruri ONNX asset as `order_koruri` with its
SHA-256. NDL block XY-cut is the default and only needs the four base assets.
See [the shared manifest format](MANIFEST_FORMAT.md).

## CUDA とバッチ処理

Linux x86-64で、CUDA 13.3に対応するNVIDIAドライバー、CUDA 13.3
ランタイム、cuDNN 9.26.1.1、ONNX Runtime Node 1.31.1を使用します。パッケージのインストーラーではCUDA EPの
取得オプション名が `cuda12` のため、`ONNXRUNTIME_NODE_INSTALL=cuda12 npm ci`
を実行してから、CUDA 13・cuDNN 9のライブラリを `LD_LIBRARY_PATH` に追加します。
配布パッケージをインストールする場合も、npmに同じ環境変数を渡します。

```sh
orono-ocr --device cuda --batch-size 16 --models-dir ./models page-*.jpg
```

`--device` の既定は `cpu` です。`--batch-size` は1〜64頁で、省略時は
逐次処理です。1を指定すると先読みが有効になります。CUDAではb1と同じ
頁内の行バッチを保ちます。CPUで2以上を指定した場合は、複数頁の
同じ方向・同じ長さの行をまとめます。Koumeは各頁を個別に
検出します。出力する頁の順序は入力順です。CUDAとCPUでは量子化演算
などの差によりOCR結果が変わることがあります。


Koume・KibinagoのFP32をCUDAで使う場合は、量子化元の3つのONNXを
同じ役割名で記録した別の検証済みmanifestを作り、`--models-dir` に渡します。
CPUの自動モデル取得先は従来のINT8バンドルです。
