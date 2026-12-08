# Gemma 4 E4B 用の投機デコードモデル

Huihui E4B Q4_K をターゲットに使った際のファイルを示します。配布元のリンクは使用したファイルを含む revision に固定しています。GGUF の SHA-256 はファイル全体の値です。

| 用途 | ファイル名 | SHA-256 | 配布元 |
| --- | --- | --- | --- |
| ターゲット | `Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf` | `64434f2da081f912729e5c4732def7303eb5244d3fee493b9675bc4e9af52d4c` | [huihui-ai・bc37dec](https://huggingface.co/huihui-ai/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-GGUF/tree/bc37dec4db35ea0fcad97be7a8c6b3f6a499616b) |
| MTP (`draft-mtp`) | `mtp-gemma-4-E4B-it-Q8_0.gguf` | `f38ae62962657c7a6303c49bbb147e9ae23634e911cfa532fac0818c2e18b665` | [ggml-org・8903cb4](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/tree/8903cb408c7df39cde2ed15fac397e6d7be92951) |
| DSpark (`draft-dspark`) | `gemma-4-E4B-it-dspark-Q8_0.gguf` | `ae02f1e61ac83786b1458d3a2d05ee89432a958cb497d2ea2227326e9b84dfe2` | [rasyosef・c6b2e71](https://huggingface.co/rasyosef/gemma-4-E4B-it-dspark-GGUF/tree/c6b2e717f79e28dfe4e55c2d7865ead59b233748) |
| MMFlash (`draft-dflash`) | `Gemma4-E4B-it-MMFlash-Q8_0.gguf` | `556e4fa30d2cd1804758fe4138e05d97fcaf5fac3700c04b9d4c1c3039f9cf7f` | [FSCCS・3ece2b6](https://huggingface.co/FSCCS/Gemma4-E4B-it-MMFlash/tree/3ece2b62c56fe235333f94be05543c40ad73a341) の重みから下記の手順で変換 |

### MTPドラフトの比較と最終設定

QAT版は通常版と区別できる保存名を使っています。最終設定はUnsloth QATのQ4_0です。

| 配布元 | 配布ファイル名 | 測定時の保存名 | SHA-256 |
| --- | --- | --- | --- |
| [Unsloth QAT・8c5a9e4](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/tree/8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/MTP) | `MTP/mtp-gemma-4-E4B-it-Q4_0.gguf` | `qat-mtp-gemma-4-E4B-it-Q4_0.gguf` | `423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605` |
| [Unsloth QAT・8c5a9e4](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/tree/8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/MTP) | `MTP/mtp-gemma-4-E4B-it-Q8_0.gguf` | `qat-mtp-gemma-4-E4B-it-Q8_0.gguf` | `c566f6885963c83a0d868f9656287ed5d4f12a2b8f0c86a20524f89a96169ed2` |
| [ggml-org・8903cb4](https://huggingface.co/ggml-org/gemma-4-E4B-it-GGUF/tree/8903cb408c7df39cde2ed15fac397e6d7be92951) | `mtp-gemma-4-E4B-it-Q4_0.gguf` | 同左 | `d19a11e4fd5019967d9296f77f4d3e139c8903909f70c3a9cf009c9af4b9b88d` |
| [Huihuiの指定・bc37dec](https://huggingface.co/huihui-ai/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-GGUF/tree/bc37dec4db35ea0fcad97be7a8c6b3f6a499616b) | `mtp-ggml-model-bf16.gguf` | `huihui-mtp-bf16.gguf` | `f784491087cdcbfdd2307648ccfc5af1c06d9aa17759587cd87078eb1c453c59` |

## MMFlash を Q8_0 GGUF に変換する

Hugging Face CLI の `hf` と llama.cpp の変換用 Python 依存パッケージを使います。ダウンロードするターゲット側の3ファイルは語彙・特殊トークン・モデル設定に使います。[公式変換コード b13077](https://github.com/ggml-org/llama.cpp/tree/9b2d8001a3c9a1451e5de7cc480833801b8f4b82)・[Google の元トークナイザー](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c)

```sh
git clone --depth 1 --branch b13077 https://github.com/ggml-org/llama.cpp.git
hf download FSCCS/Gemma4-E4B-it-MMFlash config.json model.safetensors --revision 3ece2b62c56fe235333f94be05543c40ad73a341 --local-dir draft
hf download google/gemma-4-E4B-it config.json tokenizer.json tokenizer_config.json --revision 4ecc2ba63bcac23ba4a767fc87025b1450f84c9c --local-dir target
python llama.cpp/convert_hf_to_gguf.py draft --target-model-dir target --outtype q8_0 --outfile Gemma4-E4B-it-MMFlash-Q8_0.gguf --model-name Gemma4-E4B-it-MMFlash
```

入力の `model.safetensors` の SHA-256 は `c8a11cc61141268d12d93ee8627c407bbd37ef959632ae49ddae7ccf810ef518`、`target/tokenizer.json` は `91d9cf86906f78e197021fda88214d448e5c120665d0243a8e776e046986c6bc` です。上記の変換結果は 586,872,128 バイト、アーキテクチャは `dflash`、ブロック長は16です。GGUF 内のトークナイザー種別と全262,144語の ID 順がターゲット GGUF と一致することを確認しました。
