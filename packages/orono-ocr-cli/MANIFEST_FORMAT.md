# Oronoモデルmanifest案

Hugging Faceのモデルリポジトリのルートに `manifest.json` を置きます。トップレベルは `{path, sha256, role}` の配列です。以下のSHA-256は書式の例です。配布時には各ファイルのバイト列から計算した実際の値を記載します。

```json
[
  {"path":"koume_int8_light.onnx","sha256":"0000000000000000000000000000000000000000000000000000000000000000","role":"detector"},
  {"path":"kibinago_v_int8.onnx","sha256":"0000000000000000000000000000000000000000000000000000000000000000","role":"recognizer_vertical"},
  {"path":"kibinago_h_int8.onnx","sha256":"0000000000000000000000000000000000000000000000000000000000000000","role":"recognizer_horizontal"},
  {"path":"vocab.json","sha256":"0000000000000000000000000000000000000000000000000000000000000000","role":"vocab"}
]
```

- `path` はルートからの相対パスです。各要素の先頭はASCII英数字または `_` とし、残りにはさらに `.` と `-` を使えます。区切りは `/` です。パスの重複は不可です。
- `sha256` は小文字16進数64桁です。Node CLIはダウンロード時とキャッシュ読み込み時に検証します。
- tinyの上記4ロールはそれぞれ必須で、各1件です。Python専用など別ロールの項目を追加できます。
- 語彙はUTF-8のJSON文字列配列で、要素数は8,708です。先頭要素 `""` がCTCブランクで、続く要素は認識グラフのクラス順です。
- ローカルディレクトリではmanifestを省略し、例の4ファイル名をそのまま使えます。manifestを置いた場合は指定のファイルとSHA-256を使います。

The optional Gold5 entry uses role `order_koruri`, typically with path
`koruri_gold5.fp32.onnx`. It is selected and checked when running with
`--order koruri`. The browser accepts this manifest via `manifestUrl`.
