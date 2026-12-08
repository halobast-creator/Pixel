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

`pixel-infer --model PATH` は、`save_pretrained()` で保存したPixelチェックポイントまたはPixel自由文バンドルを開きます。チェックポイント単体は `text`・`text_batch`・`pixels` に対応し、`prose` は文字モデルを同梱したバンドルで使えます。既定はCPUの2スレッドです。CUDA対応のPyTorch環境では `--device cuda` を指定できます。[RTX 5060での測定と再現手順](cuda.md)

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

## CPUでの測定

Windows上のRyzen 7 7800X3Dで、PyTorch 2.15.0+cpu・float32・CPU 2スレッドを使用しました。同じ302,592パラメータの配布モデルから、学習に含めなかった青空文庫の3作品を使って8文字ずつ貪欲生成しました。短文・文脈窓付近・窓を超える入力を各8例選び、それぞれUTF-8バイト長を3で割った余りが0・1・2のケースを含めています。各例・各経路を1回ウォームアップし、順番を交替して3回ずつ測りました。

| 実文章24例の8文字生成 | 従来経路 | 最適化経路 |
| --- | ---: | ---: |
| スループット（全生成文字数 / 合計生成時間） | 521文字/秒 | 1,222文字/秒 |
| 1要求の中央値 | 15.79 ms | 5.91 ms |
| 1要求の95パーセンタイル | 28.41 ms | 9.68 ms |

同条件でのスループットは2.35倍です。これはモデルロード後、端末描画・JSON通信を除いた測定です。別の文学192例・ニュース／ブログ128例でも両経路の8文字出力が全件一致しました。速度測定の24例は長さとバイト位相を揃えており、利用者の入力分布を表すものではありません。[各試行の計時と出力ハッシュ](measurements/inference.json) · [独立した320例の出力照合](measurements/parity.json)

同じモデルのRGB生成では、バッチ1と4、入力8・47・48・56画素、生成1・16画素の全16条件で出力が一致し、各条件の合計時間比は1.04〜1.85倍でした。48画素・バッチ1のprefillで、返すlogitsテンソルは144 KiBから3 KiBになり、追加するKVの論理サイズは72 KiB、KVが参照する実ストレージは108 KiBでした。プロセスのピークメモリは未測定です。

旧形式の学習済み記録モデル（118,464パラメータ）でも、3種類の入力長から16画素を生成した際の時間比は1.44〜1.67倍でした。構造の大きさによる計算差を確認するため、固定乱数で初期化した384幅・6層・11,337,984パラメータのPixelでも測りました。128画素から16画素を生成した時間の中央値は266.68 msから40.29 msでした。このモデルには訓練を施しておらず、文章品質は評価対象外です。[サイズ別の条件・重み・各試行](measurements/sizes.json)

### 追試

[自由文データの取得手順](../examples/japanese_prose/README.ja.md)で青空文庫の本文とUD Japanese GSDの固定版ファイルを用意します。リポジトリのルートから次を実行してください。

```sh
python -m experiments.benchmark_inference --bundle examples/japanese_prose/model --data ./prose-data --dev-report examples/japanese_prose/evaluation/dev.json --output ./timings.json
python -m experiments.check_inference_parity --data ./prose-data --bundle examples/japanese_prose/model --literary examples/japanese_prose/evaluation/literature.json --web examples/japanese_prose/evaluation/web.json --source ./ud-cache/ja_gsd-ud-test.conllu --output ./parity.json
python -m experiments.benchmark_pixel_sizes --output ./sizes.json
```
