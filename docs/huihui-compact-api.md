# 自動圧縮付きの Huihui チャット API

接続先は `http://127.0.0.1:8081/v1`、モデル名は `huihui-gemma-4-e4b` です。通常応答とストリーミングに対応しています。圧縮用の要約もこの PC の Huihui が生成します。

## 起動

1. [Huihui＋Pixel 128K](huihui-pixel-128k.md) を 8080 番で起動します。すでに起動中ならそのまま使えます。
2. 別の端末で `examples\gguf\Start-Huihui-API.cmd` を実行します。Windows 以外を含め Python から直接動かす場合は `python examples/gguf/huihui_api.py --port 8081 --upstream-port 8080` です。API の追加に必要なのは Python 3.10 以降の標準ライブラリです。API だけを終了するには、起動した端末で Ctrl+C を押します。

ブラウザーのチャットとモデル本体は 8080 番、自動圧縮付きの API は 8081 番です。どちらもこの PC のループバックで待ち受けます。

## 呼び出し例

Windows の PowerShell から、パッケージを追加せずに試せます。

```powershell
$request = @{
    model = 'huihui-gemma-4-e4b'
    messages = @(@{ role = 'user'; content = '日本語で短く自己紹介してください。' })
    max_tokens = 128
}
$body = [Text.Encoding]::UTF8.GetBytes(($request | ConvertTo-Json -Depth 10 -Compress))
$r = Invoke-RestMethod -Uri 'http://127.0.0.1:8081/v1/chat/completions' -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
$r.choices[0].message.content
```

OpenAI の Python SDK がある場合は、次のように呼べます。`api_key` は SDK を初期化するためのダミー値です。このローカル API にクラウドのキーは必要ありません。[Python SDK](https://github.com/openai/openai-python)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="local", timeout=600.0)
messages = [{"role": "user", "content": "日本語で短く自己紹介してください。"}]
raw = client.chat.completions.with_raw_response.create(
    model="huihui-gemma-4-e4b", messages=messages, max_tokens=128,
)
print(raw.parse().choices[0].message.content)
print(raw.headers["X-Context-Compressed"], raw.headers["X-Context-Final-Tokens"])
```

ストリーミングは `client.chat.completions.create(..., stream=True)` で有効になります。各イベントの `choices[0].delta.content` に回答が届きます。圧縮が必要な場合、要約と最終入力の読み込みが終わってから回答のストリームが始まります。利用できる経路は `GET /v1/models` と `POST /v1/chat/completions` です。

## 圧縮の動き

リクエストごとに、クライアントはそれまでの会話を `messages` に含めます。モデル側の `/v1/chat/completions/input_tokens` で、テンプレート、特殊トークン、ツール定義を含む入力を数えます。入力と出力予約の合計が 131,072 に収まる場合は、そのままモデルに渡します。`max_tokens` または `max_completion_tokens` を出力予約として扱い、両方に正の値がある場合は大きい方、未指定の場合は 1,024 を使います。既定の予約量は入力予算の計算に使います。

- **長い会話**では、古いターンをローカルモデルで要約し、システム・開発者の指示と最近の会話を優先して残します。現在のターンのツール呼び出しと応答は対応を維持します。
- **1 件の長い文書**でも、冒頭と末尾の質問を残し、中央部分を要約します。要約対象が長ければ複数の部分に分けて読み、まとめた結果をもう一度計数します。
- 要約では細部が省かれます。逐語的な再現が必要な原本は呼び出し元に保持してください。新しいリクエストにはクライアントが送った履歴を使用し、サーバーに会話を永続保存しません。

| 応答ヘッダー | 意味 |
| --- | --- |
| `X-Context-Compressed` | `true` は自動圧縮あり、`false` は元の入力を使用 |
| `X-Context-Original-Tokens` | 元の入力トークン数 |
| `X-Context-Final-Tokens` | 回答生成に渡った入力トークン数 |
| `X-Context-Reserved-Tokens` | 出力用に見込んだトークン数 |

`usage` は最終回答のモデル呼び出しについての値です。要約に使ったトークンは含まれません。出力予約だけで枠を使い切る場合や、保持必須の指示・ツール定義だけで枠を超える場合は、理由を添えて HTTP 400 を返します。テキストの要約に対応し、JSON 本文の受付上限は 32 MiB です。

## 実機で確認した例

RTX 5060 の 131,072 トークン枠で、同じ会話を直接送ったときと比較しました。時間は要約と最終回答を含む各 1 回の実測です。[入力・応答の測定記録](measurements/huihui-compact-api.json)

| リクエスト | 入力の変化 | 応答 |
| --- | ---: | --- |
| 日本語の会話 85 発言 | 131,344 → 127,859 | 直接接続では HTTP 400。圧縮版は最古の発言の登録番号に正答、77.58 秒 |
| 6,081 行を含む単一の日本語文書 | 131,376 → 129,881 | 文書中央の符号に正答、75.42 秒 |
| 短い質問 | 23 → 23 | 通常応答・ストリーミングとも圧縮なしで正答 |

Python SDK で簡単に上限超過を再現する場合は、上のコードの `messages` を次に差し替えます。同じ点検記録を意図的に繰り返す例です。実測では 250,045 入力が 56 トークンになり、受付番号 `KIRI-8127` が返りました。重複行の少ない文書の処理時間と圧縮率は上表のように異なります。

```python
messages = [
    {"role": "user", "content": "受付番号は KIRI-8127 です。\n" + "点検完了。\n" * 50000},
    {"role": "assistant", "content": "記録しました。"},
    {"role": "user", "content": "受付番号だけを半角で答えてください。"},
]
```
