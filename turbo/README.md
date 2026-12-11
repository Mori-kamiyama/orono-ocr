# Orono turbo（PyTorch/CUDA 超高速モード）

Orono TinyのモデルをGPU上のPyTorchで動かし、大量の画像を最大の頁/秒で処理するスクリプトです。
通常の利用は `packages/` のONNX版ランタイム（Python・Node・ブラウザ）を使ってください。
turboは、CUDA GPUで一括処理するときの研究用の高速モードです。

> **研究用です。**
> 頁/秒は、モデル読み込み・CUDAの初期化・ワーカープロセス起動を**除いた**、温まった後の値です。
> 少数頁を1回だけ処理する場合は、起動に数秒かかるため、この速度は出ません。

## 構成

| 段 | モデル | 実行 |
|---|---|---|
| 検出 | Koume＋画像ヘッド | FP16 autocast、複数頁をまとめて1回のforward |
| 認識 | Kibinago | 頁をまたいで行をまとめ、長さ違いをマスクして一括処理 |
| 読み順 | NDLOCR-Lite block XY-cut（既定）または Koruri Gold107＋O7（`--order koruri`） | XY-cutはCPUプロセス、KoruriはGPUの別ストリーム |

検出後の処理と読み順の入力作成は、spawnしたCPUプロセスで並列に実行します。
その間に、GPUは次の頁群の検出と、前の頁群の認識を進めます。
出力はONNX版CLIと同じ Orono OCR document（`schema_version` 0.1、`orono_version` 1.0）で、入力1枚につき1ファイルです。

ONNX版との違いは次のとおりです。

- 検出枠は軸平行の四辺形です（ONNX版は回転四辺形）。
- 認識・読み順はFP32またはFP16のPyTorch重みを使います（ONNX版はINT8）。
- 入力は画像ファイルだけです（PDFは未対応）。`confidence` はONNX版と同じく `null` です。

## 準備

1. CUDA版PyTorchを入れます（計測は torch 2.6.0+cu124、Python 3.11）。続けて `pip install -r turbo/requirements.txt` を実行します。
2. ネイティブ補助をビルドします。

   ```sh
   bash turbo/build_native.sh
   ```

   - **必須：** C++コンパイラ（検出の後処理 `fast_pse.so`・`kaede_pse.so`）。
   - **任意：** Rust（Koruriの読み順デコーダ）。無い場合は純Python実装を使います。順序は同じで、行数の多い頁では遅くなります。
   - **任意：** `fast_order_native.so`（Koruri特徴の補助）。無い場合はnumpy実装を使い、同じ値になります。
3. Hugging Face の `pytorch/fp32/` にある4つの safetensors を1つのフォルダに置き、`--weights-dir` で指定します。読み込み時にSHA-256を照合します。

| ファイル | SHA-256 |
|---|---|
| `koume-2.3m.safetensors` | `9f56040d9ae45be3467634ba5f4976f4c962f53ebfce19c0114130d455810118` |
| `koume-image-head.safetensors` | `7d6bfaf029d3c7d69256d1020c0a6cf8cf877f945310f79c3a97fce640dedaf9` |
| `kibinago-2.06m.safetensors` | `f03590a16a52763ff9bb2e781d6d6a10f9d9f541dc97a9cc5dc64a6fa21eb35c` |
| `koruri-7.2m-gold107-o7.safetensors`（`--order koruri`） | `69eef6008efda214bb10c1a27627433afe3276ebe058c706623c89bd5e0c34eb` |

## 使い方

```sh
python turbo/orono_turbo.py --weights-dir weights/ --batch-size 16 --workers 4 pages/*.jpg -o out/
python turbo/orono_turbo.py --weights-dir weights/ --order koruri pages/*.jpg -o out/
python turbo/orono_turbo.py --weights-dir weights/ --batch-size 1 --window 3 page.jpg -o out/ --format text
```

| オプション | 既定 | 内容 |
|---|---|---|
| `--order` | `ndl-xycut` | `koruri` で学習済み読み順 |
| `--batch-size` | 16 | 検出1回あたりの頁数 |
| `--workers` | 4 | CPU後処理のプロセス数 |
| `--window` | 自動 | 同時に受け付ける頁数の上限。`--batch-size 1` では3が最速 |
| `--precision` | `mixed` | `mixed`：検出FP16・認識と読み順FP32、`fp16`：すべてFP16 autocast、`fp32`：すべてFP32（TF32無効） |
| `--format` | `json` | `json`、`text`、`markdown` |
| `--warmup` | 0 | 先頭N枚を一度処理してから本処理を計測する |
| `--device` | `cuda` | `cpu` は動作確認用（遅い） |

終了時に、頁数・起動秒数・処理秒数・頁/秒・GPUメモリのピークを標準エラーへJSONで出します。

## トップスピード（L40S、VJRODa開発61頁）

2026-12-10、Modal L40S（CPU 17コア割当）で、61頁を3回処理した頁/秒の中央値です（毎回ディスクから画像を読み直す）。
CERは61頁・62,775字の全文CER（NFKC、空白除去）を、予測した読み順で連結して測りました。
比較対象は、同じ61頁でのONNX CPU版（Koume INT8 light × Kibinago INT8）です。

| 読み順 | 精度 | b1（受付窓3） 頁/秒 | b16 頁/秒 | CER | ONNX CPU版との差 | GPUメモリ peak（b1 / b16） |
|---|---|---:|---:|---:|---:|---:|
| NDL XY-cut | mixed | 17.0 | 27.8 | 3.959% | +0.06pt | 1.6 / 2.6 GB |
| NDL XY-cut | fp16 | **17.3** | **32.1** | 3.955% | +0.06pt | 1.7 / 2.6 GB |
| NDL XY-cut | fp32 | – | 19.4 | 3.960% | +0.06pt | – / 2.8 GB |
| Koruri Gold107＋O7 | mixed | 12.1 | **18.5** | 2.625% | −0.29pt | 1.7 / 3.4 GB |
| Koruri Gold107＋O7 | fp16 | **12.5** | 17.6 | 2.622% | −0.29pt | 1.7 / 3.4 GB |
| Koruri Gold107＋O7 | fp32 | – | 13.7 | 2.611% | −0.30pt | – / 3.4 GB |

- ONNX CPU版のCERは、NDL XY-cut 3.896%、Koruri 2.914%です。
- GPUメモリはPyTorchの割り当てピークです。キャッシュを含む確保量は、これより数GB大きくなります。
- 起動（計測外）：モデル読み込み0.4〜2.1秒、CPUプロセス起動約2.1秒、最初の1周（61頁）2〜6秒。
- 3周の出力（本文と読み順）は互いに、また最初の1周とも一致しました。
- この表は、同じコードの開発版で測った値です。このフォルダのコードは、Mac CPUの3頁で開発版と出力（本文・読み順・座標）が一致することを確認しています。

## テスト

```sh
python -m unittest discover -s turbo/tests
```

## コードの出所

`lib/` は Orono の研究用コードから、このスクリプトが使う定義だけを切り出したものです。
次の第三者コードを含みます。

- `lib/openocr_db_fpn.py`：OpenOCR（Apache-2.0、`LICENSE.OpenOCR`）
- `lib/repvit_official.py`：THU-MIG RepViT（Apache-2.0、`LICENSE.RepViT`）
- `lib/kaede_model.py` のLEM：SegHist（Apache-2.0、`LICENSE.SegHist`）
- `lib/orono_ndl_block_xy_cut.py`：NDLOCR-Lite（CC BY 4.0、帰属はリポジトリ直下の `NOTICE`）

モデルと学習データの帰属は、リポジトリ直下の `NOTICE` と重み配布の `DATASETS.md` を参照してください。
