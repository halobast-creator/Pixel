# RTX 5060でのPixel推論

CUDA対応PyTorchとプロジェクトの依存パッケージを用意し、リポジトリのルートで次を実行します。日本語を1行入力すると、配布モデルが続きを最大8文字表示します。空行で終了します。[PyTorchのインストール手順](https://pytorch.org/get-started/locally/)

```sh
python -m pixel.engine --device cuda --backend optimized --interactive --max-chars 8
```

同じGPUで日本語の長文を繰り返し補完する場合は、`pixel-infer --device cuda --cuda-graphs --interactive` または `PixelEngine(device="cuda", cuda_graphs=True)` を使えます。最初に文脈が上限（配布モデルは48画素・144バイト）に達したときにCUDA Graphを作成します。1台のワーカーで、エンジンを作成したスレッドとCUDAストリームを使い、1要求の間はモデルと演算設定を固定してください。演算設定やモデル構造を変える場合はエンジンを作り直します。

## 処理別の速度

日本語補完はUnicode文字数、RGB生成は生成した画素の総数で速度を表します。RGBの1画素は3バイトです。日本語補完の24例すべて、RGB生成の8条件すべてで、CPU最適化・CUDA参照・CUDA最適化の出力が一致しました。

| 処理 | CPU最適化 | CUDA参照 | CUDA最適化 |
| --- | ---: | ---: | ---: |
| 日本語8文字補完、1件ずつ | 1,137文字/秒 | 414文字/秒 | 671文字/秒 |
| 日本語8文字補完、1要求の中央値 | 6.31 ms | 22.25 ms | 10.75 ms |
| RGB生成、1件・入力12画素 | 2,737画素/秒 | 786画素/秒 | 1,194画素/秒 |
| RGB生成、16件同時・各入力48画素 | 5,627画素/秒 | 12,273画素/秒 | 18,428画素/秒 |
| RGB生成、64件同時・各入力48画素 | 6,978画素/秒 | 51,227画素/秒 | 71,408画素/秒 |

CUDA最適化経路では、3色分の埋め込み照会と3色分の出力分類をそれぞれ一括で計算し、位置インデックスを再利用します。同じGPUでこの変更だけを切り替えた比較では、バッチ1・4・16・64件、入力12・48画素の全8条件で1.08〜1.25倍でした。[全条件の計時と出力ハッシュ](measurements/cuda.json)

### CUDA Graphを使う常駐ワーカー

同じRTX 5060で、開発用の実文章24件を常駐ワーカーに1件ずつ渡し、各8文字を生成しました。各入力で通常・CUDA Graphの順序を交替し、同期を含めて各3回測定しています。表は生成文字の合計を全計測時間で割った値です。

| 入力 | 通常のCUDA | CUDA Graph有効 |
| --- | ---: | ---: |
| 短文8件 | 795文字/秒 | 806文字/秒 |
| 文脈上限付近8件 | 669文字/秒 | 779文字/秒 |
| 文脈上限を超える8件 | 534文字/秒 | 672文字/秒 |
| **全24件** | **649文字/秒** | **748文字/秒** |

全体のスループットはこの測定で15.3%上がりました。各要求の中央値は10.93 msから10.06 msになりました。24件すべてで、貪欲生成と温度0.7・seed 42の生成結果が、それぞれ全位置を再計算するCUDA参照経路と一致しました。グラフ作成を伴う初回の長文応答は表の集計から除いています。[入力長・ハッシュ・全試行の計時](measurements/prose-cuda-graphs.json)

## 再現

測定環境はWindows、Ryzen 7 7800X3D、GeForce RTX 5060、Python 3.13.17、PyTorch 2.11.0+cu128、Transformers 5.27.0です。両方とも同一のfloat32重みを使い、CPUは2スレッドです。各条件で1回ずつウォームアップし、実行順を交替して3回計測しました。CUDAは各計測の前後で同期しています。

自由文は青空文庫の開発用3作品から入力長とバイト位置を分散させた24例を使い、各例で8文字を貪欲生成しました。計時には文字列の処理とCPU・GPU間の転送を含みます。RGB生成は各入力に16画素を追加し、入力・出力テンソルを処理デバイスに置いて計測しています。

次のコマンドをリポジトリのルートで実行します。本文を取得済みなら2行目から再現できます。出力には新しいファイル名を指定してください。

```sh
python -m experiments.prose_corpus --output ./prose-data
python -m experiments.benchmark_cuda --bundle examples/japanese_prose/model --data ./prose-data --dev-report examples/japanese_prose/evaluation/dev.json --output ./pixel-cuda-run.json
python -m experiments.benchmark_prose_cuda_graphs --data ./prose-data --output ./pixel-graphs-run.json
```
