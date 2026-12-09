# 文章の続きをPixelが提案するローカル推論

Windows x64、llama.cpp b13077のCUDA DLL、Huihui E4B Q4_K GGUF、日本語のPixel prose bundleを使用します。文章を入力すると、CPU上のPixelが既定で末尾192文字を読み、4文字の続きをその場で予測します。Huihuiが自分の語彙で各候補を検証し、最初の不一致では本体が選んだIDを出力して未採用のKVを巻き戻します。

## ビルド

Visual Studioの「x64 Native Tools Command Prompt」で、b13077に対応するllama.cppのヘッダーを指定します。第3引数は書き込み可能な出力ディレクトリです。CUDA Toolkitは不要です。

```bat
build.cmd "%LLAMA_SRC%\include" "%LLAMA_SRC%\ggml\include" "%NATIVE_OUT%"
```

## 実行

PixelとCPU版PyTorchの入ったPythonを使用します。モデルルートには `models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf` と `llama-b13077-cu135/` を置きます。単独のGGUFファイルやDLLディレクトリは `--model` と `--runtime` でも指定できます。

```bat
python live.py --model-root "%MODEL_ROOT%" --bundle "%PROSE_BUNDLE%" --native "%NATIVE_OUT%\live-target.exe" --stream "その日の午後、私は"
```

通常は文章を直接継続します。1往復の日本語チャットには `--chat`、UTF-8ファイルには `--prompt-file` を使用します。Pixelをチェックアウトから読み込む場合は `--pixel-src` にリポジトリのルートを指定します。一時ファイルとCUDAキャッシュは `--work-dir` で指定できます。

配布版は `Start-Huihui-Live.cmd "その日の午後、私は"` でも起動できます。GPUやPixelが準備されるまで数秒かかります。生成を逐次表示するには `--stream` を追加します。

## 出力の照合

`--draft packed` が既定です。各行の浮動小数点の計算順はバッチ形状に依存するため、逐次greedyとのID差が生じることがあります。`--draft off` は本体の逐次greedy、`--draft strict` はPixelの候補ブロックを逐次greedyでも確認します。`--draft compare --report comparison.json` は同じプロンプトを3条件で最初から実行し、全出力ID・ラウンドごとの提案と採用・条件間の一致を新規JSONに記録します。レポートの時間はprefillと生成を分け、生成速度にはPixel推論、トークン化、ホスト間通信、本体検証を含めます。報告件数には生成された終了トークンを含みます。

文脈長は131,072トークン、KVは既定でQ4_0です。`--kv q8_0` も選べます。プロンプトと出力予約の合計が上限を超えるとエラーを返します。UTF-8の文字が複数トークンに分かれた場合は、文字が完成するまでPixelの提案を待ちます。公開CPUテストは `python -B test_boundaries.py` で実行できます。

## RTX 5060 8 GBでの実測

Huihui Q4_K、Q4_0 KV、Flash Attention、CPU Pixel 2スレッドの条件で、各入力・各モードを1回ずつ測りました。表の生成速度は入力処理完了後の値です。反復による速度のばらつきは未測定です。

| 入力 | モード | 出力ID数 | 本体が採用したPixel提案 | 生成ID/秒 | 逐次本体との出力ID列 |
|---|---|---:|---:|---:|---|
| 「その日の午後、私は」6 ID | off | 32 | — | 84.89 | 基準 |
| 同上 | packed | 32 | 2/52 | 50.40 | 3個目から相違 |
| 同上 | strict | 32 | 1/72 | 26.51 | 全件一致 |
| 日本語資料3,983行、130,966 ID | off | 8 | — | 26.02 | 基準 |
| 同上 | packed | 8 | 0/24 | 12.86 | 全件一致 |

長文では、冒頭の照合番号を末尾で尋ね、両条件とも `KITE-4827` を返しました。入力処理はoffで49.76秒、packedで51.39秒でした。この2入力では、採用した提案で省けた計算より、Pixelを呼ぶ費用のほうが大きくなりました。機械可読の結果には出力ID列と計時範囲を収録しています。[測定結果](measurement-summary.json)
