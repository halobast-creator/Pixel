# Gemma 4 E4B QAT 助手の語彙クラスタを復元する

Google の QAT 助手が持つクラスタ中心とトークン順序を、Unsloth の Q4_0 助手 GGUF に追加します。Huihui E4B Q4_K 本体と組み合わせて使用できます。llmash のランタイム build 789 はこの情報を読み、助手がスコアを計算する語彙を全262,144語から上位32クラスタの4,096語に絞ります。本体が各候補を検証します。[llmash の実装](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/src/models/gemma4-assistant.cpp#L282-L310)

次の3ファイルを固定リビジョンから取得します。

| 入力 | SHA-256 |
| --- | --- |
| [Unsloth の mtp-gemma-4-E4B-it-Q4_0.gguf](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/resolve/8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265/MTP/mtp-gemma-4-E4B-it-Q4_0.gguf) | `423074e537504b4f9ec5eafed5c639fac82c96631626efccacdd3c4039b20605` |
| [Google の config.json](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant/resolve/27f8d204f09f2be353d6ff0bf0d012792b13c79f/config.json) | `190a55c13f78f2634134a2a9dfc75a58489bc14513d767a16a20272d7fadbbae` |
| [Google の model.safetensors](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant/resolve/27f8d204f09f2be353d6ff0bf0d012792b13c79f/model.safetensors) | `9d0e2053067590cae9a8f4fcc57eefbe20dff90599360458ebd451e5cb5c947d` |

Windows の PowerShell で、入力をリポジトリ直下の `models` フォルダに置いた場合の例です。Python 3.12 と下記のパッケージで再現できます。

```powershell
python -m venv .venv-centroids
.\.venv-centroids\Scripts\python.exe -m pip install gguf==0.19.0 numpy==2.5.5
.\.venv-centroids\Scripts\python.exe experiments/restore_qat_centroids.py `
  --assistant models/mtp-gemma-4-E4B-it-Q4_0.gguf `
  --config models/config.json `
  --safetensors models/model.safetensors `
  --output models/qat-mtp-gemma-4-E4B-it-Q4_0-centroids.gguf
```

出力は **62,823,936 バイト**、SHA-256 は `803c825947a0c59241f6c45113da955114b4dc455ed6d9ab2ff508cf6be84c57` です。ツールは元の49/49テンソルの型・形状・全バイトを照合し、追加した2/2テンソルを公式の値と照合します。既存の出力先は、固定ハッシュと照合できた場合に再利用します。

| 追加する GGUF 項目 | 値 |
| --- | --- |
| `gemma4-assistant.masked_embedding.top_k` | UINT32、32 |
| `masked_embd_centroids.weight` | F32、2,048クラスタ × 256要素。元の BF16 の値を正確に表現 |
| `masked_embd_ordering` | I32、262,144語のトークンIDの順列 |

生成物を llmash の `llama-server` で `-md` に指定します。build 789 は既定でこのクラスタを使い、同じ助手で全語彙との対照実験をする場合は `LLAMA_DRAFT_CENTROIDS=0` で切り替えられます。[変換器の対応箇所](https://github.com/omgitsbase/llama.cpp/blob/e70817ac1a59a649f0cb2f0239708832da4aac9c/conversion/gemma.py#L839-L862)
