# Pixel 参考程度文献

**Tokenizer-free RGB pixel-color language-model research framework.**

Pixel packs UTF-8 bytes into RGB triplets and trains a causal neural network directly on `pixel_values` tensors. No learned BPE/WordPiece vocabulary is used.

## アプリからPixel推論を呼び出す

Python 3.12の仮想環境で `python -m pip install .` を実行し、`pixel-infer --interactive` を起動すると、日本語の続きを1文字ずつ表示します。モデルを一度だけ読み込んで繰り返し使えます。Pythonから同じモデルを呼び出す例です。

```python
from pixel.engine import PixelEngine

engine = PixelEngine()
print(engine.complete("今日は朝から雨が降って", max_chars=3))  # いる。
```

他の言語やプロセスからは `pixel-infer` に1行1要求のJSONを渡せます。日本語の自由文、手元のPixelチェックポイント、複数入力のRGB生成に対応しています。[推論APIとワーカーの使い方](docs/inference.md)

同じ配布モデルをRTX 5060とCPUで比較しました。日本語を1件ずつ8文字補完するとCPUが速く、48画素の文脈を64件まとめたRGB生成ではGPUが速くなりました。[CUDAの起動手順と用途別の実測](docs/cuda.md)

Huihui Gemma 4 E4B Q4_KをWindowsで動かせます。RTX 5060で自由回答を1件ずつ生成すると、FastChatは5問の中央値で175トークン/秒でした。[起動手順](docs/gguf-start.md)・[FastChatの実測と全文一致率](docs/gguf-fastchat.md)・[同時生成の実測](docs/gguf-cuda.md)

## Gemmaの本体をPixel方式へ適応させる実験

Gemma 4のTransformerの重みを引き継ぎ、入力・各層への語彙入力・出力をPixelのUTF-8 3バイト方式へ置き換える研究用実装を追加しました。ローカルのSafetensorsから変換し、新しい入出力部分を追加学習できます。CPU上の小型Gemmaで移植・学習・保存を検証する実験であり、実E4Bの会話品質や速度を確認した完成モデルではありません。[構造・変換と学習の手順・検証範囲](docs/gemma_pixel_architecture.ja.md)

## 日本語の文章を入力しながら補完する

Python 3.12の仮想環境にインストールすると、学習済みモデル付きの文章エディターを起動できます。デスクトップ版はTkを使用します。

```sh
python -m pip install .
pixel-editor
```

本文を入力すると候補が表示されます。続きを使いたいときはTabで採用し、自分で書きたいときはそのまま入力します。カーソルより前で同じ表現が現れた箇所を探し、使える文脈がなければPixelと文字n-gramで短い続きを生成します。入力と推論はPC内で処理します。

2,816文字の実文章を使った模擬入力では、候補を50回採用でき、文字入力とTabの合計を80操作（2.84%）減らせました。[エディターの操作と評価方法](examples/japanese_prose/drafting.md)

## 日本語の自由文を補完する

文章の途中までを入力すると、`pixel-complete` が続きの文字を生成します。候補文ファイルは不要です。CPUで動く学習済みモデルを同梱しています。Pythonの仮想環境で、リポジトリのルートから試せます。

```sh
python -m pip install .
pixel-complete --prompt "今日は朝から雨が降って" --max-chars 3
```

この例の出力は「今日は朝から雨が降っている。」です。学習に使わなかった作家の文学作品192か所で次の1文字が一致したのは48件、別のニュース・ブログ128文では27件でした。[評価・比較・再現手順](examples/japanese_prose/README.ja.md)

## 日本語の記録案をローカルで補完する

このフォークには日本語の設備作業記録で学習した小型モデルと、手元の候補文をモデルで順位付けする `pixel-suggest` が含まれます。次の例は入力した作業名から記録案を1件返します。Python 3.12の仮想環境で、リポジトリのルートから実行してください。

```sh
python -m pip install .
pixel-suggest --model examples/japanese_records/checkpoint --choices examples/japanese_records/choices.json --prompt "設備01｜入力：清掃｜記録案：" --limit 1
```

候補はUTF-8のJSON配列で差し替えられます。記録案の採用は利用者が決めます。[使い方・学習条件・評価結果](examples/japanese_records/README.ja.md)

## Install
```bash
pip install -e .
```

## Train
```bash
pip install -e ".[train]"
python examples/train.py --text data.txt --output_dir ./pixel-checkpoint
```

## Generate
```bash
python examples/generate.py --model ./pixel-checkpoint --prompt "Hello"
```

## Hugging Face compatibility
`PixelConfig` and `PixelForCausalLM` implement the Transformers configuration/model interfaces, including `save_pretrained()` and `from_pretrained()`. Inputs are `pixel_values` with shape `[batch, sequence, 3]`; a tokenizer and `input_ids` are intentionally not required. Use `pixel.register_auto_classes()` to register Auto classes in the active Python process.

## Comparing RGB, byte, and BPE training

[Read the paper (PDF)](paper/pixel.pdf) · [LaTeX source](paper/pixel.tex)

How does predicting an RGB triplet compare with conventional next-token training? We trained three causal Transformers from scratch on the same 448 sentences and evaluated them on the same 64 held-out combinations. The lines show three-seed means (7, 17, 27). Shading spans the smallest and largest result at each step.

![Held-out bits per byte and exact six-byte completion for RGB, next-byte, and BPE Transformers](experiments/training_comparison.png)

| Prediction unit | Parameters | Input units per sentence | Final bits per byte ↓ | Final exact suffix ↑ |
| --- | ---: | ---: | ---: | ---: |
| RGB triplet (three parallel byte heads) | 118,272 | 16 | 0.752 | 21.4% |
| Next UTF-8 byte | 118,132 | 48 | 0.222 | 100.0% |
| Next BPE token | 118,261 | 23 | 0.210 | 100.0% |

At step 300, both next-token models generated the suffix correctly on all 64 sentences for every seed. RGB matched 15, 19, and 7 suffixes across the three seeds.

Each seed uses identical batches of 32 sentences for all three models across 300 AdamW updates (learning rate 0.002). Each model has two layers, four attention heads, and width 64. We adjusted the feed-forward widths to match parameter counts within 0.12%. Sequence lengths differ, so each update can require a different amount of compute. This paired run uses its own minibatch generator, independent of model initialization.

The loss sums the negative log probabilities of the reference encoding after the first three bytes and divides by the same 45 target bytes, in bits. BPE learns its 323-token vocabulary on the training split. It can encode a familiar object name in a single token. For exact suffix accuracy, all models see the same 42-byte prefix and generate the following six bytes greedily. The result measures generalization to new combinations within this one English sentence template.

To regenerate the comparison on CPU, run the following command from the repository root.

```bash
pip install -e . matplotlib
python -m experiments.compare_training
```

[Per-seed measurements at every checkpoint](experiments/training_comparison.json)

## Transformer experiment

Can a small Pixel Transformer predict the next RGB triplet on unseen combinations of familiar words? We trained the repository's `PixelForCausalLM` from scratch on 448 synthetic sentences and reserved 64 distinct sentences for evaluation. All sentences use the same template, for example `the blue wolf saw a coin. the wolf hid the coin.` Each sentence occupies exactly 16 RGB pixels.

![Training and held-out bits per byte decline over 300 steps; exact suffix matches fluctuate late in training](experiments/heldout_transformer.png)

| Model | Held-out bits per predicted byte ↓ | Exact six-byte suffixes ↑ |
| --- | ---: | ---: |
| Untrained Pixel | 8.036 | 0 / 64 |
| Position-only baseline | 1.154 | 0 / 64 |
| Pixel after 300 steps | **0.772** | **10 / 64** |

The loss scores all 45 bytes after the first pixel using the true preceding pixels. The suffix test gives the model 14 pixels and asks it to generate the final two greedily, including the repeated object name. The baseline learns a separate byte distribution at each position from the training split. At step 275, Pixel reproduced 39 suffixes, dropping to 10 at the final step. This single-seed run shows lower average prediction loss on the template, with inconsistent exact recall.

**Reproduce on CPU.** The model has 118,272 parameters, two layers, four attention heads, and a hidden size of 64. The run uses AdamW, a learning rate of 0.002, batches of 32, and seed 7. From the repository root, run

```bash
pip install -e . matplotlib
python -m experiments.train_transformer
```

The script regenerates the figure and the [per-step measurements and package versions](experiments/heldout_metrics.json).

## Mathematical result
An 8-bit RGB pixel has (256^3=2^{24}) possible states. A sequence of (N) pixels has (2^{24N}) possible states, i.e. a finite representational capacity of (24N) bits. This is a cardinality result, **not** proof of semantic compression, improved learning, or performance scaling.

- Paper: [paper/pixel.tex](paper/pixel.tex)
- Lean proof: [formal/Pixel.lean](formal/Pixel.lean)
- Tests: [tests](tests)

## Research caveat
RGB byte packing is exactly a reversible grouping of three UTF-8 bytes. It removes subword tokenization but does not reduce the underlying byte information. Learned color encoders and claims of improved expressivity require separate experiments and formal arguments.

## License

Pixel is distributed under the [MIT License](LICENSE).
