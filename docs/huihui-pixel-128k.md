# Huihui + Pixel で 128K の日本語生成

Windows x64 の RTX 5060 8 GB で Huihui Gemma 4 E4B Q4_K と日本語 Pixel を組み合わせます。Huihui の GGUF が宣言するコンテキスト長は 131,072 トークンです。チャットのテンプレート、入力文書、質問、生成する回答を合わせてこの枠を使います。1 リクエストが枠の全体を使えるように、ランチャーはスロットを 1 個に設定します。

## Web チャットを起動する

プログラムから長い会話を継続する場合は、8081 番の [自動圧縮付き API](huihui-compact-api.md) を使えます。

1. モデルの配置手順に従い、同じ親ディレクトリに `models`、`llmash-v0.6.2a-cu13`、`centroid-assistant` を配置します。配布済みの Pixel 候補表はリポジトリに同梱されています。[Huihui と llmash の配置](gguf-start.md)・[QAT 助手の作成](qat-centroids.md)
2. リポジトリ直下から次を実行してください。既に配置してあるモデルをそのまま指定できます。

   ```powershell
   $root = Read-Host 'モデルとランタイムを配置した親フォルダー'
   .\examples\gguf\Start-Huihui-Pixel128K.ps1 -ModelRoot $root
   ```

3. ブラウザーで `http://127.0.0.1:8080/` を開きます。同じサーバーを OpenAI 互換の `POST /v1/chat/completions` からも利用できます。モデル名は `huihui-gemma-4-e4b` です。終了するには起動した端末で Ctrl+C を押してください。別ポートは `-Port`、ファイルの配置確認は `-DryRun` で指定できます。

配布ランチャーを実際に Chrome で開き、入力欄から日本の首都を質問して、回答「東京」が表示されることも確認しました。

長い文書に続けて質問するときは、同じサーバーで文書を先頭に置き、末尾の質問を変えてください。共通するトークン列の KV キャッシュを再利用できます。再起動後や文書の先頭を差し替えたときは、対応する入力を再計算します。

## 手元の文章から Pixel にその場で提案させる

逐次版では、CPU の日本語 Pixel が実際の文章の末尾を読み、続きの数文字を生成します。Huihui がそれを GPU でまとめて検証し、確定した出力だけを次のラウンドに渡します。候補を追跡したいときは `--report`、出力を逐次 greedy と照合したいときは `--draft compare` を使用できます。[ビルド、起動、ログの見方](../examples/gguf/live/README.md)

「その日の午後、私は」の続きを 32 トークン生成したところ、まとめて照合する `packed` は Pixel の候補 52 件中 2 件を採択し 50.40 tok/s、本体の逐次生成は 84.89 tok/s でした。バッチ形状による数値差があり、この例では生成列が異なりました。逐次再検証する `strict` は 26.51 tok/s で、本体単独と 32 ID すべて一致しました。

別の 3,983 行の日本語文書では、逐次版にも 130,966 入力トークンを渡し、冒頭の番号 `KITE-4827` を正しく取得しました。終了記号を含む 8 出力 ID が本体単独と一致しました。Pixel はこの例で 24 件を提案し、採択は 0 件でした。短い回答の生成区間は逐次版 12.86 tok/s、本体だけで 26.02 tok/s でした。高速な対話には上記の Web 版を、個々の提案の観察には逐次版を使用できます。

## Pixel の候補をどう使うか

Web 版は日本語の入力断片 1,070 件を CPU の `PixelEngine.complete` に与え、生成した続き（最大 8 文字）を Huihui のトークナイザーで変換した表を使います。直前の 2 トークンに対して後続が複数回観測され、最多候補が過半数を占める組を 157 件保存しています。モデルは元の Huihui GGUF を使用します。学習済み重みの変更はありません。[生成器・入力断片・ハッシュ](../examples/gguf/pixel-lookup)

llmash の `ngram-cache` は入力中の反復も参照し、静的表は候補の重み付けやフォールバックに使われます。次にクラスタ付き QAT MTP が候補を提案し、Huihui が候補を検証します。集計された「ドラフト採択数」には、この両方式が含まれます。[使用したランタイムの実装](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/common/ngram-cache.cpp#L163-L169)

### 候補の出所を確認した例

未使用の入力「その日は久しぶりに美術館に行くことに」の続き 24 トークンを調べました。推論ログと表を照合し、入力中の反復からは提案できない位置で、Pixel が提案した句点と改行を Huihui が連続採択したことを確認しました。空表に替えた対照では lookup の提案は 0 件でした。「川の水が濁って見えるのには、ちゃんとした理由」の続きでも試し、こちらは Pixel の提案が 0 件でした。どちらも通常生成・空表＋QAT・Pixel 表＋QAT の出力が 24 ID すべて一致しました。この 2 例は出所の検査用に選んだものです。[採択記録](measurements/huihui-pixel-attribution.json)・[ログ照合ツール](../experiments/trace_pixel_lookup.py)

この美術館の 1 文を 128K の配布設定で交互に各 4 回計ると、24 ID はすべて一致し、Pixel 表＋QAT の中央値は 126.27 tok/s（121.19～129.42）、空表＋QAT は 144.54 tok/s（137.07～147.89）でした。この例では Pixel の 2 件の採択があっても、ほかの候補を検証する費用がかかり、約 13% 遅くなりました。[反復ごとの測定値](measurements/huihui-pixel-128k.json)

## 長文での測定

llmash build 789、Flash Attention 有効、F16 KV、バッチ 2,048、マイクロバッチ 512、QAT の最大提案長 2 を使用しました。表はすべて同一の RTX 5060、同一モデル、同一入力です。短文は異なる日本語の自由回答 3 問、長文は台帳を読んで日本語で作業計画を書く 1 問です。各回答は 256 トークン生成しました。長文ではあらかじめ 130,560 トークンを実際に処理し、続く 2 回は同じ入力の 130,559 トークンを再利用しています。

| 構成 | 短文 3 問のデコード中央値 | 長文デコード 2 回（tok/s） | 長文の初回入力＋1トークン | 長文の再質問から回答完了まで |
| --- | ---: | ---: | ---: | ---: |
| Huihui 単体 | 113.57 tok/s | 56.25 / 56.37 | 68.86 秒 | 4.62 / 4.60 秒 |
| 空表＋QAT | 162.37 tok/s | 76.62 / 80.81 | 69.59 秒 | 3.41 / 3.25 秒 |
| **Pixel 表＋QAT** | **158.06 tok/s** | **76.86 / 80.85** | **71.32 秒** | **3.40 / 3.27 秒** |

初期設定（本体・助手の Q4_0 KV、バッチ 1,024、マイクロバッチ 256）でも同じ Pixel 表で短文 3 問を測定し、中央値は 101.70 tok/s でした。配布設定は 158.06 tok/s だったため F16 と大きいバッチを採用しました。両者を一緒に変更した比較です。

デコード速度は最初のトークンを除いた 255 トークンをサーバーのデコード時間で割った値です。統合版は単体比で長文デコードが約 40% 高速でした。空表との比較では、長文の対応する 2 回とも生成文のハッシュとドラフト採択数が一致しました。この入力で Pixel 表自体による追加の高速化は確認できませんでした。同じ設定・温度 0 でも、反復 1 回目と 2 回目の自由回答は異なりました。自由回答の品質は採点していません。統合版の観測ピークはシステム全体の GPU 使用量 7,199 MiB、サーバーのワーキングセット約 10,561 MiB でした。[測定データ](measurements/huihui-pixel-128k.json)

新しく起動したサーバーで次を実行すると、先頭に 2 個の登録番号を埋め込んだ日本語の台帳を生成し、実際のチャット API で別々に照会できます。文書・質問を含む使用量、実計算・再利用トークン、生成結果、所要時間を記録します。どちらかが不正解か、入力長・キャッシュ条件を満たさない場合は失敗します。

```powershell
python experiments/verify_huihui_context.py --port 8080 --output chat-proof.json
```

配布ランチャーで 6,443 行の日本語台帳を入力すると、最初の質問では 130,942 トークンを新規に計算し、68.89 秒で原簿番号 `FUJI-589862` を正答しました。質問を控えの番号に変更すると、130,941 入力のうち 130,923 トークンを再利用し、0.143 秒で `SORA-274381` を正答しました。各応答の使用量は 10 出力トークンです。

同じサーバーの `/completion` にトークン ID を渡して上限も照合しました。131,039 入力＋32 出力では `truncated=false`、131,040 入力＋32 出力では `truncated=true` でした。後者でも `tokens_evaluated=131040`、`cache_n + prompt_n = 131013 + 27`、出力 32 を確認しました。このビルドで `--no-context-shift` が有効な場合、最後の ID を応答に加えてから上限到達を記録し、次の生成を停止します。[ランタイムの停止条件](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/tools/server/server-context.cpp#L2392-L2415)・[実測 JSON](measurements/huihui-pixel-128k.json)

生成速度の 3 条件を再測定するには、リポジトリ直下から次を実行します。空表には新しく用意した 0 バイトのファイルを使います。各コマンドは独立したサーバーを起動し、同じトークン列を投入して終了します。[ベンチマーク](../experiments/bench_gguf_long.py)

```powershell
$server = Join-Path $root 'llmash-v0.6.2a-cu13/llama-server.exe'
$target = Join-Path $root 'models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf'
$qat = Join-Path $root 'centroid-assistant/qat-mtp-gemma-4-E4B-it-Q4_0-centroids.gguf'
$empty = New-TemporaryFile
python -m experiments.bench_gguf_long --server $server --model $target --output target.json
python -m experiments.bench_gguf_long --server $server --model $target --draft-model $qat --lookup-cache $empty.FullName --output empty.json
python -m experiments.bench_gguf_long --server $server --model $target --draft-model $qat --lookup-cache examples/gguf/pixel-lookup/pixel.ngram --output pixel.json
```
