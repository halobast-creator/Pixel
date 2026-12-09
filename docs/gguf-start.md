# WindowsでHuihuiのローカルチャットを起動する

長い文書を使う場合は、Pixel の候補を Huihui が検証する 131,072 トークン版を起動できます。[128K 版の起動と実測](huihui-pixel-128k.md)

Windows x64とNVIDIA GPU向けの手順です。llama.cpp b13077のCUDA 13.5版で、Huihui Gemma 4 E4B Q4_Kを実行します。単独チャットでは入力中の反復とQAT Q4_0ドラフトが候補を出し、本体モデルが採否を決めます。[起動スクリプト](../examples/gguf/Start-Huihui.ps1)

## ランタイムとモデルを配置する

任意の配置先を1つ決め、その下に `llama-b13077-cu135` と `models` の2フォルダーを作ります。表のZIPを両方とも**同じ** `llama-b13077-cu135` に展開し、`llama-server.exe` と `cudart64_13.dll` が並ぶことを確認してください。[b13077 リリース](https://github.com/ggml-org/llama.cpp/releases/tag/b13077)

| Windows用ZIP | SHA-256 |
| --- | --- |
| [llama-b13077-bin-win-cuda-13.5-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13077/llama-b13077-bin-win-cuda-13.5-x64.zip) | `553194b3c8a9206aa686b2afe26b7f1ee8fe77194cd5ab6fb71888bcd37c4e09` |
| [cudart-llama-bin-win-cuda-13.5-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13077/cudart-llama-bin-win-cuda-13.5-x64.zip) | `c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba` |

GGUFは次の名前で `models` に保存します。Q4_K本体がすでにある場合は同じファイルを使用できます。

| 配布元のファイル | ローカルの保存名 | SHA-256 |
| --- | --- | --- |
| [huihui-ai の Q4_K 本体](https://huggingface.co/huihui-ai/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-GGUF/resolve/bc37dec4db35ea0fcad97be7a8c6b3f6a499616b/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf) | `Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf` | `64434f2da081f912729e5c4732def7303eb5244d3fee493b9675bc4e9af52d4c` |
| [UnslothのQAT版 MTP/mtp-gemma-4-E4B-it-Q4_0.gguf](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/resolve/8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/MTP/mtp-gemma-4-E4B-it-Q4_0.gguf) | `qat-mtp-gemma-4-E4B-it-Q4_0.gguf` | `423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605` |

PowerShellの `Get-FileHash -Algorithm SHA256 -LiteralPath <ファイル名>` で照合できます。

## 起動する

リポジトリ直下のPowerShellで、配置先の絶対パスを入力します。ドライランの `missing_files` が空なら、次のコマンドで起動できます。

```powershell
$root = Read-Host 'ランタイムとmodelsフォルダーの共通の親フォルダー'
.\examples\gguf\Start-Huihui.ps1 Chat -ModelRoot $root -DryRun
.\examples\gguf\Start-Huihui.ps1 Chat -ModelRoot $root -Port 8080
```

| モード | スロット数 | 合計コンテキスト | 生成設定 |
| --- | ---: | ---: | --- |
| Chat | 1 | 4096 | ngram-modとQAT MTPの併用、MTP最大3、バッチ256・マイクロバッチ64、Flash Attentionオフ |
| FastChat | 1 | 4096 | llmash build 789、ngram-modとクラスタ付きQAT MTPの併用、MTP最大2、Flash Attentionオン |
| Parallel | 4・8・16（既定8） | 4096・8192・16384 | 各スロット1024トークン、Flash Attentionオン |
| Edit | 1 | 4096 | ngram-modで一致長8・候補長4〜48、Flash Attentionオン |
| Baseline | 1 | 4096 | 通常生成、Flash Attentionオン |

同時リクエスト数を増やすには、Parallelモードで `-ParallelSlots` を指定します。RTX 5060で16件を同時に各192トークン生成した2回の測定では、全件の合計は経過時間当たり812.48トークン/秒（中央値）、個々の応答のデコードは54.59トークン/秒（中央値）でした。

```powershell
.\examples\gguf\Start-Huihui.ps1 Parallel -ModelRoot $root -ParallelSlots 16 -Port 8081
```

Chat以外を使うときはコマンドの `Chat` を表のモード名に変えます。モデルの読み込み後、既定ポートでは [Web UI](http://127.0.0.1:8080/) を開けます。OpenAI互換APIのベースURLは `http://127.0.0.1:8080/v1`、モデルIDは `huihui-gemma-4-e4b` です。全モードとも温度の既定値は0です。終了は起動したPowerShellで **Ctrl+C** を押してください。

## FastChatを追加する

1. Windows CUDA 13用の `llmash-runtime-win-cuda-13-x64.zip` を取得します。SHA-256は `dc1e24fc43bca37c8db449f8cc9bf089584a20792204458102f1685b218331e3` です。配置先の直下に `llmash-v0.6.2a-cu13` を作り、その中に `llama-server.exe` と付属DLLをまとめて展開します。[v.0.6.2-alpha 固定ZIP](https://github.com/omgitsbase/llmash/releases/download/v.0.6.2-alpha/llmash-runtime-win-cuda-13-x64.zip)
2. 配置先の直下に `centroid-assistant` を作ります。復元手順のスクリプトで、`--output` にその中の `qat-mtp-gemma-4-E4B-it-Q4_0-centroids.gguf` を指定してください。Q4_K本体は既存の `models` から読み込みます。[必要な入力と生成手順](qat-centroids.md)・[生成スクリプト](../experiments/restore_qat_centroids.py)
3. `.\examples\gguf\Start-Huihui.ps1 FastChat -ModelRoot $root -DryRun` で `missing_files` が空であることを確認し、`-DryRun` を外して起動します。

FastChatは `--reasoning off --reasoning-budget -1` で起動します。このビルドでは前者が会話テンプレートの既定値を `enable_thinking=false` に設定します。Web UIのThinking設定を明示すると、リクエスト側の選択が優先されます。[ランタイムの引数処理](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/common/arg.cpp#L3683-L3694)・[Web UIの設定処理](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/tools/ui/src/lib/services/chat.service.ts#L1136-L1149)

## 同じ資料に続けて質問する

同じサーバーのChatモードで長い資料を続けて使う場合は、`/v1/chat/completions` のリクエストに `"cache_prompt": true` を渡し、共通の本文を質問より前に置きます。42件の記録から毎回異なる受付番号を取り出す試験では、初回の後の5問で1,108〜1,109トークン分を再利用しました。送信から返答終了までは中央値320 msから74 msになり、キャッシュの有無とも6問に正答しました。再利用できるのは前の要求と一致する入力の先頭部分です。
