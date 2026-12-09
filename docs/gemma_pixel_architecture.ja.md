# GemmaをPixelの入出力へ移す実験

この実験は、Gemma 4の学習済みTransformerを残し、文章の入出力をPixelの「UTF-8を3バイトずつ扱う方式」に置き換えるための実装です。今使っているGemmaの重みを出発点として、Pixel形式で文章を学習するモデルを作ります。

**変換した直後は、新しい入出力が未学習です。元のGemmaの会話能力を引き継いだ完成モデルにはなっていません。** この段階で確認するのは、重みの移植と追加学習の経路が正しく動くことです。実E4Bでの品質、速度、メモリ使用量は別途評価する必要があります。

実装は[モデル本体](../pixel/gemma_pixel.py)と[ローカルチェックポイントの変換](../pixel/gemma_conversion.py)に分かれています。

## 何がPixelになるのか

Pixelでは、テキストのUTF-8バイト列を先頭から3バイトずつまとめ、R・G・Bの3成分として扱います。画像として描画する必要はありません。例えばASCIIの `ABCDEF` は、`[65, 66, 67]` と `[68, 69, 70]` の2ステップになります。日本語などでは、3バイトの区切りが常に文字の境界と一致するわけではありません。

今回のモデルは、この入出力形式とGemmaのTransformerを組み合わせます。

| 部分 | 元のGemma | この実験のGemma-Pixel |
| --- | --- | --- |
| 入力の区切り | 元のトークナイザーが作るトークン | UTF-8の固定3バイト群 |
| 主入力の埋め込み | トークンIDから語彙行列を参照 | R・G・Bそれぞれの256値の埋め込みを合成 |
| 層ごとの入力（PLE） | 元のトークンIDに対応する埋め込み | 新しいRGB埋め込みから各層の入力を作る |
| Transformer | Gemma 4のdecoder | 同じ構成と学習済み重みを再利用 |
| 出力 | 元の語彙に対する予測 | 次のR・G・Bをそれぞれ256クラスで予測 |
| 学習対象 | 元のモデルの設定による | 既定では新しいRGB入出力。必要に応じて本体も更新 |

PLEは *Per-Layer Embeddings* の略で、Gemmaが各Transformer層へ渡す追加の入力です。主入力の語彙行列だけを交換しても、この経路に元のトークンIDへの依存が残ります。そのため、この実験ではPLE用の入力もPixel形式に交換します。

元の小型PixelのTransformerブロックへGemmaの重みをそのまま詰め替える実装ではありません。Gemmaの内部構成を維持することで、既存の重みを再利用できる範囲を確保します。元の語彙に対応した入出力行列は、新しいRGB入出力の学習済み重みとしては使いません。

### 3つの出力headの制約

元のPixelと同様に、3つのheadは、それまでに入力された完全な3バイト群を見て次の群を予測します。同じ群のGは生成済みのRを参照せず、Bも同じ群のR・Gを参照しません。この独立性は実装の仕様です。UTF-8のバイト同士の関係をどこまで学べるかは、適応学習後に検証する必要があります。

## 最初に動かす：小型モデルでの確認

リポジトリのルートから実行します。Gemma用の追加依存は、実装で検証するTransformersの版を固定しています。

```sh
python -m pip install -e '.[gemma,dev]'
python -m experiments.smoke_gemma_pixel \
  --output /tmp/gemma-pixel-smoke \
  --steps 80
```

`gemma` extraは `transformers==5.27.0` を使用します。この確認ではランダム初期化した4層の小さなGemma構成を使い、CPU上で変換と短い学習を試します。実E4Bの重みを取得する手順ではありません。

この確認の目的は、RGB入力、PLE、出力head、loss、重みの保存・読み込みがつながっていることと、新しい入出力へ勾配が流れることです。小さなデータでlossが下がっても、Gemmaの知識を移せたことや、日本語の会話ができることの証明にはなりません。

### 実行記録

実行した条件と結果は、[小型実験の記録](../experiments/gemma_pixel_smoke.json)を参照してください。この記録は実装の動作確認用です。実E4Bの学習結果や、既存のGGUF推論との性能比較としては扱いません。

CPU・FP32・80ステップの実行で、移植対象の65テンソルが元モデルと完全一致し、RGB部分の学習後にも凍結した本体が変化しないことを確認しました。学習テキストのbits per byteは7.999から0.315へ下がりました。ごく短い定型文を反復した3窓の学習なので、一般的な日本語能力の指標にはなりません。

smoke実験には、3バイト境界にそろえたプロンプトから一定数の群を生成する検査も含みます。UTF-8を厳密に復号し、成功したかをJSONに記録します。これは任意のプロンプトや自動停止に対応する会話インターフェースではありません。

## 手元のGemmaチェックポイントを変換する

入力は、ローカルに用意した非量子化のGemma 4チェックポイントです。Hugging Face形式の `config.json` とsafetensorsの重みを使用します。モデルをネットワークから自動取得する機能はありません。

```sh
python -m experiments.convert_gemma_to_pixel \
  --source /path/to/hf-gemma \
  --output /path/to/pixel-gemma \
  --dtype bfloat16
```

ここで行うのは、対応するTransformerの重みを移し、RGB用の新しい入出力を初期化して保存する処理です。変換記録も保存し、どのチェックポイントから何を再利用したかを確認できるようにします。出力は未適応のモデルです。変換先には存在しないディレクトリを指定してください。既存ディレクトリは空でも上書きしません。

現在の対象はGemma 4のdenseなテキストbackboneです。GGUFや量子化済みチェックポイントは入力にできません。今テストしているQ4_KのGGUFファイルを、そのままPixelモデルに変換するツールではありません。同じモデルに対応する非量子化の重みを用意して移植・適応学習し、実用化する際の量子化や推論実装は、その後の段階になります。

`--dtype` は変換後の計算・保存精度の指定です。これを変更しても、RGBの入出力を学習したことにはなりません。

## テキストで適応学習する

`train.txt` と `heldout.txt` は、内容が重複しないUTF-8のプレーンテキストとして用意します。評価用の文章を学習に混ぜると、未使用の文章への適応を確認できなくなります。

```sh
python -m experiments.adapt_gemma_pixel \
  --model /path/to/pixel-gemma \
  --train-file train.txt \
  --eval-file heldout.txt \
  --output /path/to/adapted \
  --steps 100 \
  --block-pixels 128 \
  --batch-size 1 \
  --device cpu \
  --dtype float32
```

`--block-pixels` の単位はGemmaのトークンではなく、3バイトの群です。100ステップは動作を確かめるための例であり、実E4Bの能力を回復するために十分な学習量を示すものではありません。

既定ではGemmaのTransformerを凍結し、新しいRGB主入力、PLE用入力、出力headを学習します。本体も適応させる場合は `--unfreeze-backbone` を追加します。凍結した入出力学習と、本体も更新する学習を、未使用データのlossや文章品質で比較してください。

### 学習時のメモリ

Transformerを凍結しても、その前段のRGB埋め込みまで勾配を戻す必要があります。そのため、学習時の中間状態を保存するためのメモリは必要です。凍結は、本体のパラメータ更新を止める設定であり、推論時と同じメモリ量にする設定ではありません。

例ではCPUを指定しています。実E4Bを扱う場合はCPUでもモデルに応じたRAMが必要で、小型実験が動いたことから実E4Bの学習が動くとは判断できません。特に、Q4_Kの推論ができる8GB GPUで、この非量子化モデルの適応学習もできるとは想定していません。まず小型構成で手順を確認し、実モデルでは読み込みと短い学習ステップのピーク使用量を測定する必要があります。

### 今の学習はbyte cross-entropy

学習の教師信号は、テキストをUTF-8へ変換した正解バイトです。Gemmaが生成した文章を入力データにすれば、教師の文章を学ぶ *sequence-level distillation* の基準線として使えます。ただし、現在のCLIが教師Gemmaを呼んで文章を生成するわけではありません。

元Gemmaの語彙に対する確率と、Pixelの3つの256クラスの確率は、そのまま比較できません。同じ位置が同じ文字列を指すとは限らず、出力する事象も違います。この実装には、語彙や位置を対応付けたlogit蒸留は含まれていません。

## 初期版で扱う範囲

初期版は、プレーンテキストの次バイト群予測と適応学習を扱います。既存のGemmaチャット実行環境へ、そのまま差し替えるモデルではありません。

| 項目 | 初期版の扱い |
| --- | --- |
| 主入力・PLE・3つの出力head | RGB形式で実装 |
| 学習済みTransformerの再利用 | ローカルの対応チェックポイントから移植 |
| BOS / EOS | 元Gemmaの意味を引き継ぐ処理は未実装 |
| chat template・role・制御トークン | 未対応。文字列化するだけで元の機能を再現したとは扱わない |
| 画像・音声などのmultimodal入力 | 未対応 |
| `generate()`・KV cache | 未対応 |
| 元のPixelEngine・GGUFランタイムへの組み込み | 未対応 |

モデルが予測するのは0〜255のバイトです。出力が常に有効なUTF-8になる保証はありません。実際の文章生成を追加する際には、プロンプトのバイト長を3で割った端数、最終1〜2バイト、停止条件、不正なUTF-8の扱いも実装・評価する必要があります。

## 次の評価で確かめること

実モデルでの移植を評価する際は、次を分けて確認します。

1. **重みと学習経路。** Transformerの対象重みが移植され、新しい入出力が更新されること。凍結時には本体の重みが変わらないこと。
2. **文章の予測。** 学習に使っていない日本語・タイ語・英語などでlossを測り、不正なUTF-8や末尾の扱いを確認すること。
3. **能力の保持。** 生成経路と会話制御を実装した後、元モデルと同じ課題で指示追従、文章補完、コード、推論を比較すること。
4. **実行コスト。** 同じ入力文、出力する文章量、品質条件で、時間・bytes/sec・ピークRAM/VRAMを測ること。

異なる入出力単位のモデル間でlossを比較するときは、正解テキストの有効バイト数で正規化した指標を使用します。例えばbits per byteは、対象テキストの負の対数尤度を合計し、有効バイト数と `ln(2)` で割った値です。paddingや評価対象外のバイトは分母・分子から除外し、同じ文章を比較します。

速度も、Gemmaのtokens/secとPixelの3バイト群/secを直接比較しません。UTF-8の3バイト化は重みの圧縮方式ではなく、必ず3倍速になる仕組みでもありません。語彙行列の削減による効果と、文章あたりの処理ステップ数の変化は、実測で確認します。

## 設計の参考にした一次資料

実装上の構成は、[Gemma 4 E4Bの公式設定](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json)と、[Transformers 5.27.0のGemma 4実装](https://github.com/huggingface/transformers/blob/v5.27.0/src/transformers/models/gemma4/modeling_gemma4.py)で確認しています。

学習済みモデルの内部を再利用しながら入出力の表現を変更する研究はあります。これらは移植を試す根拠になりますが、この実装のGemma 4・RGB方式の品質を保証するものではありません。

- [WECHSEL — Effective initialization of subword embeddings for cross-lingual transfer of monolingual language models（NAACL 2022）](https://aclanthology.org/2022.naacl-main.293/): トークナイザーを変更し、内部パラメータを再利用する転移方法。
- [FOCUS — Effective Embedding Initialization for Monolingual Specialization of Multilingual Models（EMNLP 2023）](https://aclanthology.org/2023.emnlp-main.829/): 新しい語彙の埋め込みを初期化し、追加学習する方法。
- [Universal Cross-Tokenizer Distillation via Approximate Likelihood Matching（NeurIPS 2025）](https://proceedings.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html): Gemma 2などのsubwordモデルをbyte単位へ移す実験。対応する文字列区間の尤度を整合させる。この初期版のbyte cross-entropyとは異なる方法であり、固定3バイト群への適用には境界と確率の扱いを検討する必要がある。
- [Cross-Tokenizer LLM Distillation through a Byte-Level Interface（CustomNLP4U 2026）](https://aclanthology.org/2026.customnlp4u-1.9/): 異なるトークナイザーのモデル間で、byte確率を共通のインターフェースとして使う蒸留方法。

ALMの論文では、特殊トークンを変更した場合の性能低下も報告されています。BOS・EOSや会話制御は、実用化に向けて独立に検証する項目です。入力方式を変更しただけで元モデルの機能が保たれるとは想定していません。
