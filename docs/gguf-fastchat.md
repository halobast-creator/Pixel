# RTX 5060での日本語チャット生成

WindowsのRTX 5060 8 GBで、Huihui Gemma 4 E4B Q4_Kを使って1件ずつ生成しました。256トークンの自由回答5問では、llmashの高速設定が中央値174.50 tok/s、応答を受け取るまでの時間が1.516秒でした。5問とも目標の300 tok/sには届いていません。原稿の一箇所訂正では720.34 tok/sに達し、3件とも訂正後の全文が期待値と一致しました。[モデルとドラフト](gguf-drafts.md)・[語彙クラスタの復元方法](qat-centroids.md)

## 用途別の比較

従来設定はllama.cpp b13077とQAT Q4_0 MTP深さ3、高速設定はllmash v0.6.2aと語彙クラスタを復元したQAT Q4_0 MTP深さ2です。両方とも長さ8のn-gram照合を併用しました。速度と応答時間は各設問を1回ずつ処理した中央値です。

| 手製の設問 | デコード tok/s（従来 → 高速） | 応答時間 ms（従来 → 高速） | 2設定の出力全文一致 | 期待全文一致（従来・高速） |
| --- | ---: | ---: | ---: | ---: |
| 自由回答5問、各256トークン | 150.77 → 174.50 | 1,735 → 1,516 | 0/5 | 正解文なし |
| 提示された原稿の一箇所訂正3問 | 612.84 → 720.34 | 313 → 282 | 3/3 | 各3/3 |
| 答えが定まる短答6問 | 121.99 → 197.64 | 93 → 54.5 | 6/6 | 各6/6 |
| 連絡文・掲示などの短文5問、自然終了 | 156.61 → 162.21 | 453 → 438 | 4/5 | 正解文なし |

短答の出力は各2～6トークンで、初回トークンを除く計時区間は短くなります。自由回答と短文の一致数は、同じ設問に返した文字列を空白も含めて比較したものです。内容の質と短文の指定字数への適合は採点していません。

## 同じ自由回答5問での内訳

| ランタイム | 助手・条件 | デコード中央値 tok/s |
| --- | --- | ---: |
| llmash | 深さ3、語彙クラスタ有効 | 170.79 |
| llmash | 深さ3、同じ重みで語彙クラスタ無効 | 160.66 |
| llmash | 深さ2、語彙クラスタ有効、再測定 | 176.90 |
| llama.cpp b13077 | 深さ3、バックエンド側で貪欲サンプリング | 164.82 |
| ik_llama.cpp 7718388 | 本体のみ | 74.77 |
| ik_llama.cpp 7718388 | 深さ1 | 85.47 |
| ik_llama.cpp 7718388 | 深さ3 | 80.48 |

この表の各設定ではn-gramを無効にしました。llmashの深さ3では、語彙クラスタを切り替えても5件の回答は全文一致し、速度の中央値は6.3%上がりました。ikの深さ1・3は、同ランタイムの本体単独とそれぞれ0/5一致でした。ランタイム間ではFlash Attentionやサンプリングの実装・設定も異なります。[設定・設問別の採択数と出力ハッシュ](measurements/gguf-fastchat.json)

## 計時条件

全ランタイムでデコード速度を `1000 × (predicted_n − 1) / predicted_ms` に揃えました。最初のトークンは入力処理で得られます。応答時間は非ストリーミングの送信から受信までです。温度0、seed 42、思考出力無効、並列数1、文脈長4096とし、ウォームアップ1回を除外しました。各要求でプロンプトキャッシュを無効にし、前の要求のプロンプトを再利用していません。[既存設問と期待値](measurements/gguf-cuda.json)

別の教師強制測定では、b13077の本体が事前に生成したトークン列を同じ本体に4位置ずつ与え、同期と各位置のargmaxまでを測りました。5問×2回、各192位置で、48呼び出しの平均を求めてから10試行の中央値を取ると **10.493 ms/呼び出し、381.2検証位置/秒** でした。実際の自由回答では助手が候補を生成し、本体が棄却した位置以降を再計算します。381.2は固定済みのトークンを検証した処理能力です。[集計値と測定条件](measurements/gguf-fastchat.json)

## 初見の設問と別のドラフトでの検証

元の設問とは別の日本語自由回答5問でも、FastChatは中央値174.48 tok/sでした。別途Huihuiに作らせた32回答から次のトークンを引く静的な辞書を作り、同じ5問で比較したところ、辞書を追加した設定は169.36 tok/sでした。両設定で全文が一致したのは1問です。

元の自由回答5問に戻して、NVIDIAのBolt E4B用DFlashで最大7個の候補を提案し、Huihui本体で検証すると124.08 tok/sでした。同じ5問でFastChatを公開ベンチから再測定した結果は **174.92 tok/s** で、前回の174.50 tok/sの試行と5回答すべての全文が一致しました。[NVIDIAのドラフト](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash/blob/0949a2eb7152ec6fda1a91ff9302aecbcd464fbf/README.md)・[追加実験の集計](measurements/gguf-fastchat.json)

FastChatで別に測った英語の自由回答は191.81、英語のPython実装依頼は210.35、タイ語の自由回答は186.68 tok/sでした。それぞれ5問、各256トークンで打ち切り、内容やプログラムの正しさは未採点です。書式付き日本語原稿の訂正4問は855.56 tok/sで、改行を含む訂正後の全文が期待値と4件とも一致しました。

BoltのドラフトだけをBF16からQ4_0にすると、同じ5問で124.08から135.88 tok/sに上がりました。ikで独立したGemma 3 270M ITの候補をHuihuiの語彙に再変換する構成は、候補長3で64.63、候補長7で45.99 tok/sでした。ikのJacobi CLIも別の3問で比較しました。各問192トークンを生成し、各問の先頭1トークン以降の区間を合計すると、通常CLIは98.34、Jacobiは44.19 tok/sでした。

FastChatの初回測定では、5問を通じて初回を除く1,275トークンのうち578個がドラフトから採用されました。残り697個を本体の検証回数として換算すると、1回平均10.50 msで1.83トークン進んだ計算です。この時間のまま300 tok/sに達するには平均3.15トークンが必要です。

## FastChatの再測定

下のPowerShellはリポジトリのルートから実行します。サーバーは空いているローカルポートで起動し、測定後に終了します。モデルのフォルダー構成は起動スクリプトと共通です。[モデルの準備](qat-centroids.md)

```powershell
$modelRoot = Read-Host 'モデルを配置したフォルダー'
$target = Join-Path $modelRoot 'models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'
$draft = Join-Path $modelRoot 'centroid-assistant/qat-mtp-gemma-4-E4B-it-Q4_0-centroids.gguf'
$server = Join-Path $modelRoot 'llmash-v0.6.2a-cu13/llama-server.exe'
$questions = (Get-Content docs/measurements/gguf-cuda.json -Raw -Encoding UTF8 | ConvertFrom-Json).prompts
$promptsFile = New-TemporaryFile
4..8 | ForEach-Object { $questions."free-$_".prompt } | ConvertTo-Json | Set-Content -Encoding UTF8 $promptsFile
$previousCentroids = $env:LLAMA_DRAFT_CENTROIDS
try {
    $env:LLAMA_DRAFT_CENTROIDS = '1'
    python -m experiments.bench_gguf --chat --server $server --model $target --draft-model $draft `
        --prompts-file $promptsFile --parallel 1 --ctx-size 4096 --gpu-layers 999 --n-predict 256 `
        --output fastchat-result.json --server-args --no-ui --cache-ram 0 --fit off -fa on `
        --reasoning off --reasoning-budget -1 -bs -ngld 999 -b 256 -ub 64 `
        --spec-type 'ngram-mod,draft-mtp' --spec-draft-n-max 2 --spec-ngram-mod-n-match 8 `
        --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 48
} finally {
    $env:LLAMA_DRAFT_CENTROIDS = $previousCentroids
}
```

結果JSONの `runs[0].median_normalized_decode_tps` が設問ごとのデコード速度の中央値です。`tokens_per_wall_second` は全要求の生成トークン数を送受信も含む経過時間で割った値です。
