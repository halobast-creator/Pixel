# Pixel推論ワーカー

`pixel-infer` はローカルモデルを一度ロードし、標準入力が閉じるまでJSON Linesの要求を順に処理します。重みは要求間で共有し、各生成の文脈とKVキャッシュは要求ごとに作ります。プロセス間通信にはUTF-8を使います。ネットワーク接続や常駐サービスの登録は必要ありません。

## 始める

Python 3.12の仮想環境でリポジトリのルートから実行します。初回の依存パッケージの取得後、推論はオフラインで動きます。

```sh
python -m pip install .
pixel-infer --interactive --max-chars 16
```

対話モードで文章を入力すると、続きが生成された文字から順に表示されます。同じモデルで繰り返し入力でき、空行で終了します。最初の文字までの時間と生成速度は、モデル読み込み後・入力確定後の値です。

アプリから使うときは `pixel-infer --threads 2` でJSON Linesモードを起動します。次の1行を入力すると、返答の `suffix` をJSONとして読み取れます。ワーカーは1行ごとに応答をフラッシュします。進捗や起動エラーは標準エラー出力に出ます。

```json
{"id":1,"mode":"prose","prompt":"今日は朝から雨が降って","max_chars":3}
```

```json
{"id":1,"ok":true,"suffix":"いる。"}
```

UTF-8ファイルに複数行の要求を保存して標準入力へリダイレクトするか、アプリから子プロセスの標準入力に1行書き、標準出力から1行読みます。`id` は省略可能な文字列または整数です。形式の誤った行には `ok:false` と `error` を返し、次の要求を処理します。記載例ではJSONのUnicodeエスケープを日本語に展開しています。

| mode | 入力 | 出力 | 用途 |
| --- | --- | --- | --- |
| `prose`（既定） | `prompt`, `max_chars` | `suffix` | Pixelと文字モデルで指定文字数の続きを生成。任意で `temperature`、`seed` を指定 |
| `text` | `prompt`, `max_new_pixels` | `suffix` | 生のPixelで3バイト単位に貪欲生成し、UTF-8に復号 |
| `text_batch` | `prompts`, `max_new_pixels`, 任意で `batch_size` | `suffixes` | 複数の生テキスト入力をまとめて生成し、入力順に返す |
| `pixels` | `pixel_values`, `max_new_pixels` | `pixels` | [バッチ, 文脈長, 3] の0〜255の整数配列から貪欲生成。出力には新しい画素だけを含む |

生成長の既定値は8です。`text` と `text_batch` は生成する場合、各入力がUTF-8で3バイト以上必要です。生のバイトモデルが不正なUTF-8を出した部分は置換文字になります。元バイトをそのまま必要とするアプリでは `pixels` を使用してください。

## 自分のモデルを使う

`pixel-infer --model PATH` は、`save_pretrained()` で保存したPixelチェックポイントまたはPixel自由文バンドルを開きます。チェックポイント単体は `text`・`text_batch`・`pixels` に対応し、`prose` は文字モデルを同梱したバンドルで使えます。既定はCPUの2スレッドです。CUDA対応のPyTorch環境では `--device cuda` を指定できます。ここでの性能・配布動作の検証環境はCPUです。

```python
from pixel.engine import PixelEngine

engine = PixelEngine("examples/japanese_records/checkpoint")
suffixes = engine.generate_text_batch(
    ["設備01｜入力：清掃｜記録案：", "設備02｜入力：点検｜記録案："],
    max_new_pixels=5,
)
print(suffixes)
```

`PixelEngine()` のオブジェクトを再利用すると、Python内で標準入出力の直列化を省けます。`generate_pixels()` の戻り値は選択したデバイス上のuint8テンソルです。異なる長さの文字列は `text_batch` が有効な文脈長とUTF-8の位相でまとめます。

## 推論の仕組み

最適化経路は既存Transformerと同じ重みで最後の位置のRGB予測を計算します。続きの画素を処理する際、各層の注意機構で既出画素のkey/valueを再利用します。絶対位置埋め込みを使うため、先頭が文脈窓から外れたら位置を振り直して計算します。

自由文生成では文字候補が共有する画素をまとめて評価し、確定した画素の状態を次の生成に渡します。候補文字に使うバイトだけをテンソルから取り出して採点します。`--backend reference` で全位置を再計算する従来経路を選べます。学習用の `forward` とチェックポイント形式は互換です。
