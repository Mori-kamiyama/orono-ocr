# @orono-ocr/web

ブラウザ内（ONNX Runtime Web / WASM・WebGPU）だけで完結する日本語縦書き・横書きページOCRライブラリ（公開準備版）。サーバーへ画像を送信せず、Python版 `orono-ocr` と同じ `orono-document` JSON（本文・4点座標・読み順）を返します。

## 使い方

```js
import * as ort from "onnxruntime-web";
import { OronoWeb } from "@orono-ocr/web";

const ocr = await OronoWeb.create({
  ort,
  detUrl: "/models/koume_int8_light.onnx",
  recVerticalUrl: "/models/kibinago_v_int8.onnx",
  recHorizontalUrl: "/models/kibinago_h_int8.onnx",
  vocabUrl: "/models/vocab.json",   // 利用者が用意する語彙（8,708要素、[0] は CTC ブランク。下記）
});

const doc = await ocr.readImageData(imageData);
console.log(doc.lines.map((line) => line.text).join("\n"));
```

## モジュール構成

- `src/pse.mjs`: 1024pxレターボックス前処理と PSE（Progressive Scale Expansion）領域拡張
- `src/ctc.mjs`: 短辺64px・1chインク正規化と CTC greedy デコード（8,707文字辞書）
- `src/contour.mjs`・`src/rotated_quad.mjs`: PSE領域の外輪郭を近似し、最小面積の回転四辺形を当てはめる処理
- `src/ndl_xycut.mjs`: 既定のNDLOCR-Lite block XY-cut読み順
- `src/xycut.mjs`: `sortReadingOrder` を直接使う既存利用者向けの読み順規則
- `demo/index.html`: ドラッグ＆ドロップで動作するスタンドアロンブラウザデモ雛形

## ONNX 入出力の契約（実モデルで確認済み）

`test/fixtures/onnx-io-contract.json`（`scripts/dump_onnx_io.py` が実ファイルから書き出し、SHA-256 付き）が正本で、`test/io.test.mjs` が `src/index.mjs` の `DET_IO` / `REC_IO` と突き合わせます。

| グラフ | 入力 | 出力 |
|---|---|---|
| 検出 Koume（FP32・INT8 light） | `x` float32 `[1,3,1024,1024]`、`valid` **bool** `[1,1024,1024]` | `lem`、`page_tokens`、`text_logits` `[1,2,1024,1024]`、`image_logits`（本ライブラリは `text_logits` だけを使う） |
| 認識 Kibinago（縦） | `x` `[batch,1,length,64]` | `logits` `[batch,length/16,8708]` |
| 認識 Kibinago（横） | `x` `[batch,1,64,length]` | `logits` `[batch,length/16,8708]` |

前処理はPython単体版のtinyパイプラインに合わせています。
- 検出: 長辺1024に `cv2.INTER_AREA` 相当で縮放し、白い余白を加えてImageNet正規化します。最近傍のアフィン変換で有効マスクを作り、8画素未満の核を除いてからPSEで膨張します。残った外輪郭に回転四辺形を当てはめ、元ページの座標に戻して画像内に収めます。
- 認識: 回転四辺形の辺長で縦横を判定し、8ビットのグレースケールから白境界の透視変換で短辺64の行画像を切り出します。補間の座標は1/32画素単位です。長辺を16の倍数に白でパディングし、縦横と長さで分けて最大32行ずつ推論します。
- 語彙: 認識グラフは 8,708 クラス（0 = ブランク、c = chars[c−1]）。**語彙ファイルは npm 配布物に含めません**（学習チェックポイント由来で、配布判断が済んでいないため。NOTICE のとおりONNX重みも同梱しません）。利用者は `scripts/export_vocab.py` で手元の Kibinago・Maguro・Shirauo のチェックポイント（辞書は同一）から `vocab.json` を書き出し、`vocabUrl` で指します。リポジトリには `assets/vocab.json` を置き、ローカルのテストだけが参照します。

## 出力文書のモデル来歴
`models.detector` / `models.recognizer` / `models.reading_order` は Python の正本ビルダー（`orono_document.build_document`）と同じく `name` と `version` を必ず持ちます。`OronoWeb.create()` は取得した ONNX のバイト列の SHA-256 を計算し、検出は `sha256:<hex>`、認識は `vertical=sha256:<hex>;horizontal=sha256:<hex>` を `version` に記録します（グラフはバイト列で ort に渡します）。直接 `new OronoWeb(...)` で作り `modelVersions` を渡さない場合は `"unverified"` を記録し、版を捏造しません。検出の `frame` は `rotated` です。読み順にはNDLOCR-Liteの参照リビジョンを記録します。`recognize(imageData)` は `readImageData` の別名です。

## 検証

```sh
npm test
ORONO_NDL_JSONL=<VJRODa61保存済みJSONL> npm test
ORONO_ORT_WEB=<onnxruntime-web> ORONO_ONNX_DIR=<onnx dir> node --test test/real-onnx.test.mjs   # 実グラフ
```

Python参照のフィクスチャは `scripts/gen_golden.py`（`orono_pages.letterbox`、`orono_contract.rectify`）で作ります。
Python単体版の回転四辺形と透視変換は `test/fixtures/rotated-tiny.json` に固定しています。Mac CPUでの実画像比較はNode CLIの `scripts/parity.mjs` で再現できます。

### Optional Koruri Reading Order

Serve the model files and their `manifest.json` over HTTPS or localhost.
Use the shared Tiny manifest format. Include an `order_koruri` entry for
the Koruri FP32 ONNX graph.

```js
import * as ort from "onnxruntime-web";
import { OronoWeb } from "@orono-ocr/web";

const ocr = await OronoWeb.create({
  ort,
  manifestUrl: "./models/manifest.json",
  order: "koruri",
  executionProviders: ["wasm"],
});
const doc = await ocr.readImageData(imageData);
```

Koruri uses WASM for the order graph. By default `order` is `ndl-xycut` and
the browser skips the optional ONNX asset. Manifest mode verifies all selected
assets, including the vocabulary. Direct model URLs are supported for NDL.
