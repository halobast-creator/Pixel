# Huihui本体で複数のドラフト候補を一括検証する

Huihui E4B Q4_Kで、同じ文脈に続く候補を複数のKV系列に分け、候補をまとめて検証する時間を測った。モデルの重みは公開FastChatと同じで、検証器にはWindows CUDA版のllama.cpp b13077を使用した。以下は記録済みの候補を渡した本体の処理時間である。[単独チャットの生成速度](gguf-fastchat.md)

## どの候補を検証したか

Huihui本体がQAT助手を使って日本語5問に回答する際、助手の各段の上位3候補と本体が確定したトークンIDを記録した。1段目の第1候補を助手に入力して2段目の候補を得ているため、2段目の枝は1段目の第1候補からだけ伸びる。検証バッチの先頭行には直前に確定したトークンを置き、各行のargmaxから次に確定できるID列を求めた。

| 検証バッチ | 先頭行 | 1段目の候補 | 第1候補に続く2段目 | 固定20状態で確定できたID数 |
| --- | ---: | ---: | ---: | ---: |
| 3行 | 1 | 1 | 1 | 43 |
| 5行 | 1 | 3 | 1 | 46 |
| 7行 | 1 | 3 | 3 | 50 |

各問でラウンド0・24・48・72を事前に選んだ。この20状態における7行の平均前進量は2.50トークンだった。同じ5問のログ全体で、正解が2トークン先まで記録されている696ラウンドを数えると2.08だった。3行と5行はそれぞれ1.83、2.00だった。これらは元の生成が訪れた状態での値で、分岐を有効にして新しく生成すると訪れる状態も変わる。

## RTX 5060での実測

各状態と幅を2回ウォームアップして6回測定した。時間は各幅120呼び出しの中央値。参照値は、同じ経路を独立した1系列の本体に1トークンずつ入力して計算した。

| 検証バッチ | 本体のデコードとGPU同期 | CPUで全行のargmaxを取るまで | 参照と同じargmaxのノード | 確定ID列が参照と一致した状態 |
| --- | ---: | ---: | ---: | ---: |
| 3行 | 10.91 ms | 10.98 ms | 60/60 | 20/20 |
| 5行 | 10.17 ms | 10.29 ms | 95/100 | 18/20 |
| 7行 | 10.02 ms | 10.20 ms | 138/140 | 20/20 |

7行の差異2件はいずれも選ばれた経路の外にあった。5行では2状態で最終トークンが変わった。全6反復で同じ結果だった。異なるバッチ形状でargmaxに差が出た数値上の原因は未特定である。

同じ測定を全696状態に広げ、各状態・各幅を6回ずつ実行した。表の確定数は1状態につき1回だけ数えた値。ID/秒は全呼び出しで確定したIDの合計を、CPUのargmaxを含む実測時間の合計で割った値である。

| 検証バッチ | 確定ID数／696状態 | argmax込み中央値 | 本体検証の確定ID/秒 | 確定ID列が独立参照と一致した状態 |
| --- | ---: | ---: | ---: | ---: |
| 3行 | 1,268 | 10.95 ms | 165.56 | 683/696 |
| 5行 | 1,397 | 10.30 ms | 193.54 | 680/696 |
| 7行 | 1,448 | 10.19 ms | 202.11 | 681/696 |

固定20状態で7行を検証した値は242.41 ID/秒で、全696状態の値を約20%上回った。全696状態では7行の確定ID列が独立参照と異なる例が15件あった。いずれの計時も本体の検証に限られ、候補の生成、共有KVの準備と巻き戻し、採用後の状態の更新、通信は含まない。[集計値・計時条件・不一致箇所](measurements/gguf-branch-verification.json)

### GPUでargmaxを求める場合

`--gpu-argmax` では、各系列のgreedyサンプラーがGPUで選んだIDを公開APIから読み取る。参照用の独立1系列はCPUで全語彙を走査する。固定20状態を両方のモードで測り直すと、計時対象の1,800ノードすべてで選択IDが一致した。argmax込み時間の中央値は、3行で10.913→10.817 ms、5行で10.236→10.126 ms、7行で10.160→10.061 msだった。各ノードでサンプラーがホストに返すlogits・確率・候補の件数がゼロであることも確認した。PCIeの実転送量は未測定である。

全696状態でも、計時した12,528呼び出しの62,640ノードでCPU方式とGPU方式の選択IDが一致した。同じバッチを独立した逐次計算と比較すると、GPU方式でも7行の確定ID列が異なる状態は15件あった。

| 検証バッチ | GPUでの選択を含む中央値 | 本体検証の確定ID/秒 |
| --- | ---: | ---: |
| 3行 | 10.92 ms | 165.94 |
| 5行 | 10.20 ms | 195.24 |
| 7行 | 10.10 ms | 204.05 |

7行で確定した1,448個を696状態で割ると、1回の検証で平均2.08トークン進む。この前進量で単独生成を300 tok/sにするには、候補の生成と採用後の更新まで含めて1ラウンド平均6.94 ms以内に収める必要がある。

## 固定20状態を再現する

64ビットWindows、RTX 5060、対応するCUDA DLLを同梱したb13077のランタイムを使った。ビルドには同じリビジョンの `include` と `ggml/include` が必要。Visual Studioのx64 Native Toolsコマンドプロンプトで、リポジトリのルートから実行する。引数の `runtime-dir` は `llama.dll` と `ggml-cuda.dll` があるディレクトリ。[固定版のヘッダー](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82)

```bat
cl /nologo /std:c++17 /MD /EHsc /O2 /DNOMINMAX /I"path\to\llama.cpp\include" /I"path\to\llama.cpp\ggml\include" experiments\probe_gguf_branches.cpp /Fe:probe_gguf_branches.exe
probe_gguf_branches.exe "path\to\runtime-dir" "path\to\Huihui-Q4_K.gguf" docs\measurements\gguf-branch-cases.txt new-results.csv
probe_gguf_branches.exe "path\to\runtime-dir" "path\to\Huihui-Q4_K.gguf" docs\measurements\gguf-branch-cases.txt new-gpu-results.csv --gpu-argmax
```

入力は1行1状態で、設問番号、ラウンド番号、親トークン列の長さ、その長さ分のID、1段目の3候補、主枝の2段目の3候補の順。親の最後のIDを検証バッチの先頭に置く。CSVは状態・幅・反復ごとに、計時値、確定数、選んだ枝、最後の確定ID、各ノードのargmaxと参照値を記録する。[固定入力](measurements/gguf-branch-cases.txt)

全696状態を測るには、圧縮した入力を新規ファイルに展開し、同じ検証器に渡す。[全状態の入力](measurements/gguf-branch-cases-full.txt.gz)

```bat
python -m gzip -d docs\measurements\gguf-branch-cases-full.txt.gz
probe_gguf_branches.exe "path\to\runtime-dir" "path\to\Huihui-Q4_K.gguf" docs\measurements\gguf-branch-cases-full.txt full-results.csv
```
