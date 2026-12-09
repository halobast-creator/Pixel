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

QATの逐次経路で上位候補を記録すると、検証した700回の先頭位置で、本体の確定IDは第1候補に368回（52.57%）、上位3候補に494回（70.57%）含まれました。5問の確定IDは全1,280個をAPI応答と照合しました。集計JSONの `synthetic_acceptance_diagnostic` は、別途、候補採用を人為的に指定して処理時間を測った項目です。[候補の包含率と測定条件](measurements/gguf-fastchat.json)

同じQAT助手の候補をHuihui本体の複数のKV系列に分ける実験では、1段目と2段目に3候補ずつ置いた7行バッチを測定しました。[候補分岐の検証時間とargmaxの照合](gguf-branch-verification.md)

### CUDAのどこに時間がかかるか

日本語自由回答5問を、FastChatの既定設定、CPUスレッド1・ポーリング無効、既定設定の順に実行しました。各設定のデコード中央値は **175.20、175.16、174.11 tok/s** で、全回答の文字列が一致しました。各要求の先頭250 msを除いて200 ms間隔で読み取ったGPU使用率の中央値は、2回の既定設定で98%と99%でした。全93サンプル中の最高温度は68°Cで、温度によるハードウェア減速の表示はありませんでした。

別の測定では、サーバーと同じプロセスのCUPTI 13.3でウォームアップ後の96トークンの要求を記録しました。入力処理を含む683.36 msのうち、CUDAカーネルが1個以上実行されていた時間は532.56 msでした。Q4_Kの行列ベクトル積は13,350回で、同種のカーネル間の重複を除いた時間は308.49 msです。ホストの同期待ち485.28 msのうち479.42 msはGPUの活動と重なりました。プロファイラによる速度低下は未校正です。[GPU計測と単独要求の内訳](measurements/gguf-fastchat.json)

計測で上位に現れた3列の行列ベクトル積を従来カーネルへ切り替えて同じ5問を生成しました。`GGML_CUDA_MMVQ_WR=0` と `GGML_CUDA_MMVQ_ONE_ROW=1` の組み合わせは146.04 tok/s、後者を0にすると151.77 tok/sでした。FastChatには既定のカーネルを使っています。[固定版のカーネル選択](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/ggml/src/ggml-cuda/mmvq.cu#L1781-L1822)

Q4_Kの3列カーネル自体もNVRTC 12.8でコンパイルし、1ワープ当たりの行数と1ブロック当たりのワープ数を9通り比較しました。16層の実重みと固定した合成入力を使い、9通りすべてで既定形状と589,824個のFP32出力がビット一致しました。16層を巡回した21ラウンドの対応時間比の幾何平均では、FFNのゲートと上方向投影を融合した演算は1.17%、注意のQ投影は1.49%短縮しました。同じFFN層を繰り返すと既定形状が最速でした。これはカーネル単体での差です。[比較条件と時間](measurements/gguf-fastchat.json)

### 小型の独立ドラフト

同じ日本語5問について、Gemma 3 270Mのコピーの共有埋め込みをHuihuiの語彙順に並べ替えました。対応のなかった15語には未知語の行を割り当てました。他の235テンソルは元のドラフトとバイト単位で一致しました。ikで候補長3の再トークン化を省くと64.75 tok/sで、変換ありの64.63 tok/sと5問すべての回答が一致しました。並べ替えたドラフトをb13077で使った場合は85.95 tok/sでした。[計測値とドラフトの識別情報](measurements/gguf-fastchat.json)

b13077の公式サンプルをもとに、このドラフトの上位候補を最大4本に分岐し、深さ3までHuihuiで検証する単体プログラムも試しました。日本語3問を各192トークン生成した中央値は本体単独98.45、分岐あり61.56 tok/sでした。285回中260回で実際に分岐し、第2候補以降から58トークンを採用しました。本体単独と出力IDが全文一致したのは1/3件でした。[分岐設定と実測件数](measurements/gguf-fastchat.json)

### 温度0.7での日本語自由生成

同じ日本語5問について、要求の温度を0.7、seedを42にして各256トークンを生成しました。b13077では、ドラフトが確率的に選んだ候補を本体とドラフトの確率比から検証する方式も比較しました。[b13077の検証処理](https://github.com/ggml-org/llama.cpp/blob/9b2d8001a3c9a1451e5de7cc480833801b8f4b82/common/sampling.cpp#L792-L835)

| ランタイムと設定 | デコード中央値 tok/s | 採用候補数 / 提案候補数 |
| --- | ---: | ---: |
| b13077、本体のみ | 97.93 | — |
| b13077、QAT最大3候補をgreedyで作りID照合 | 149.74 | 603 / 1,993 |
| b13077、QAT最大3候補を確率的に作り棄却サンプリング | 156.02 | 633 / 1,919 |
| llmash、FastChat | **167.61** | 546 / 1,649 |

設問ごとに1回ずつ測定し、生成内容の品質は採点していません。公開ベンチで温度を指定するには `--server-args` の前に `--temperature 0.7` を加えます。b13077で確率的な候補を使う場合は、通常のQATドラフトを `--draft-model` に指定し、`--server-args` に `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-sampling probabilistic --spec-draft-p-min 0` を渡します。[計時値と比較条件](measurements/gguf-fastchat.json)

### KVキャッシュと短いn-gram照合

同じHuihui Q4_K本体で、FastChatのKVキャッシュ精度とn-gram照合長を変えました。既存の自由回答5問は各256トークン、並列数1、温度0です。表の採択数は5問の合計で、n-gramとMTPの両方を含みます。

| 条件 | デコード中央値 tok/s | 採択トークン数 |
| --- | ---: | ---: |
| F16キャッシュ、既定の8トークン照合 | 174.16 | 578 |
| 本体のKとVをQ8_0 | 104.68 | 17 |
| 本体のKとVをQ4_0 | 105.26 | 9 |
| F16キャッシュ、4トークン照合、提案長2〜8 | 181.24 | 594 |

本体と助手の両方のKとVにQ8_0を指定した追試は105.91 tok/sでした。4トークン照合は、同じ5問を新しいプロセスで再測定して180.94 tok/sでした。

設定選びに使っていない日本語6問を用意し、既定、4トークン照合、4トークン照合、既定の順に同じGPUで測定しました。既定のデコード中央値は170.13と170.24 tok/s、4トークン照合は171.47と171.30 tok/sでした。送受信込みの合計速度は既定が167.71と166.50 tok/s、4トークン照合が166.61と166.65 tok/sで、改善の方向が揃いませんでした。設定間で生成文が全文一致した例は0/6、同じ設定の再測定では各6/6です。4トークン照合は別の短答6問すべてで期待値と一致しました。自由回答の内容品質は未採点です。[設問ごとの計時・設定・生成文のハッシュ](measurements/gguf-cache-and-lookup.json)

温度0.7で5問を生成した際は、既定の語彙クラスタ付き助手で169.11 tok/s、全語彙を扱う助手でGPU内の確率検証を許可すると159.45 tok/s、同じ助手で確率検証を無効にすると165.61 tok/sでした。別の64トークン生成で計算グラフを記録し、確率検証を許可した場合だけドラフト分布の出力 `mtp_chain_q`（F32、40×2）が現れることを確認しました。[固定版のドラフト分布生成](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/src/models/gemma4-assistant.cpp#L441-L449)

## FastChatの再測定

資料庫のカード整理、雨量の記録、合唱練習の役割分担について、日本語で1件ずつ質問しました。通常の会話APIで各256トークンを生成し、MTPの最大提案長だけを2段・3段・3段・2段の順に変え、毎回サーバーを起動し直しました。

| 順番 | MTPの深さ | デコード中央値 tok/s | 送受信込み tok/s | 採用数／提案数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 179.29 | 176.24 | 365/968 |
| 2 | 3 | 166.46 | 162.14 | 381/1,335 |
| 3 | 3 | 166.20 | 161.47 | 381/1,335 |
| 4 | 2 | 179.02 | 177.20 | 365/968 |

3段では367個多く提案して16個多く採用し、3問ともデコードは遅くなりました。同じ深さの再測定では3問すべてで回答が全文一致し、深さを変えた比較では1問で一致しました。自由回答の品質は採点していません。FastChatの起動設定には2段を使います。[質問・各試行の速度と回答ハッシュ](measurements/gguf-mtp-depth-chat.json)

3段で最低提案確率 `--spec-draft-p-min 0.50` を指定した試行は166.16 tok/s、送受信込み163.42 tok/sでした。この3問では他の3段の両試行と提案数・採用数・回答全文が一致しました。

配布ランチャーの2段設定で同じ3問をストリーミングすると、ウォームアップ後の接続開始から最初の本文まで中央値46 ms、256トークンを生成して完了通知が届くまで中央値1.463秒でした。3問すべてで完了通知 `[DONE]` を受け取り、結合した本文はストリーミングを使わない1回目の回答とバイト単位で一致しました。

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

上の深さ比較の3問を再現するときは、`$promptsFile` に次の設問を書き、同じコマンドで `--spec-draft-n-max` を2または3に設定します。各試行で新しい出力ファイル名を指定します。

```powershell
$depthPrompts = (Get-Content docs/measurements/gguf-mtp-depth-chat.json -Raw -Encoding UTF8 | ConvertFrom-Json).prompts
9..11 | ForEach-Object { $depthPrompts."$_" } | ConvertTo-Json | Set-Content -Encoding UTF8 $promptsFile
```

上のコマンドで `--spec-ngram-mod-n-match 4 --spec-ngram-mod-n-min 2 --spec-ngram-mod-n-max 8` を指定すると、4トークン照合を試せます。Q8_0のKVを本体・助手の両方に指定する場合は、`--server-args` の後に `-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0` を追加します。新規6問で比較する際は、次のコードで `$promptsFile` を作り、試行ごとに別の `--output` を指定します。

```powershell
$heldOut = (Get-Content docs/measurements/gguf-cache-and-lookup.json -Raw -Encoding UTF8 | ConvertFrom-Json).fresh_prompts
$promptsFile = New-TemporaryFile
1..6 | ForEach-Object { $heldOut."holdout-$_" } | ConvertTo-Json | Set-Content -Encoding UTF8 $promptsFile
```
