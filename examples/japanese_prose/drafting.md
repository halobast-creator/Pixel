# 日本語下書きエディター

リポジトリのルートで `python -m pip install .` を実行し、`pixel-editor` を起動します。配布wheelからインストールする場合も、同じコマンドで起動できます。学習済みモデルをパッケージに同梱しています。依存パッケージの初回取得後はオフラインで利用できます。

公開フォークから直接導入する場合は、Python 3.12の仮想環境で `python -m pip install https://github.com/halobast-creator/Pixel/archive/refs/heads/main.zip` を実行してください。Linuxなどで `import tkinter` が失敗する場合は、そのPythonに対応するTkを用意してください。

文章を入力して少し待つと、カーソル位置の続きを別欄に表示します。Tabまたは「採用」で挿入し、「元に戻す」で採用前の状態に戻せます。「保存…」は指定したファイルへUTF-8で書き出します。「全文コピー」で他のアプリへ移せます。未保存の本文を閉じるときは保存の確認が出ます。

補完にはカーソルより前の最大8,192文字を使います。末尾と一致する4文字以上の表現が前にあれば、過去に書いた続きを最大8文字提案します。使える履歴がないときはPixelと文字n-gramから最大3文字を生成します。改行や反復などで候補を短くし、2文字未満なら表示を見送ります。

## 実文章による模擬入力

文学は3作品の24か所、現代文はニュース・ブログから32文を選びました。前回の自由文評価に使った箇所・文を除外し、モデルと混合重みを固定しました。文学では同じ作品の直前最大8,192文字が書かれた状態、現代文では同一文の先頭32文字だけが書かれた状態から始めます。評価対象は文学1,792文字、現代文1,024文字です。

各位置で候補全体が次の原文と一致すればTabを1回押し、それ以外は次の1文字を手入力する条件です。採用できる部分だけを切り出す操作は認めていません。削減数は「原文の文字数 − 手入力文字数 − 採用Tab数」です。

| 提案方法 | 文学での削減数 / 1,792 | 現代文での削減数 / 1,024 | 全体の採用回数 | 全体の削減率 |
| --- | ---: | ---: | ---: | ---: |
| 従来の8文字固定 | 0 | 0 | 0 | 0.00% |
| 短いモデル生成のみ | 52 | 10 | 44 | 2.20% |
| エディターの文書内補完＋短いモデル生成 | 59 | 21 | 50 | 2.84% |

エディター方式では2,073件の候補のうち50件が原文と完全に合い、操作数は2,816から2,736になりました。これは候補の採否を正しく即決できた場合のシミュレーションです。ローマ字の物理打鍵数、IME変換、候補を読む時間、実利用者の入力速度は測定していません。現代文と文学では利用できる文脈の長さが異なります。[入力位置・方式別集計](evaluation/drafting.json)

## 再現

[自由文モデルの再現手順](README.ja.md)で青空文庫の本文とUD Japanese GSDの固定版テストデータを準備し、リポジトリのルートから実行します。

```sh
python -m experiments.evaluate_drafting --data ./prose-data --bundle examples/japanese_prose/model --previous-test examples/japanese_prose/evaluation/literature.json --previous-web examples/japanese_prose/evaluation/web.json --source ./ud-cache/ja_gsd-ud-test.conllu --output ./drafting-test.json
```

文学は青空文庫の太宰治『走れメロス』、宮沢賢治『銀河鉄道の夜』、中島敦『山月記』です。現代文はUD Japanese GSD contributorsによるr2.15公式テスト（CC BY-SA 4.0）で、原文はGoogle UDT 2.0由来です。評価用JSONに作品ID・文IDと計数を収めました。[文学作品の出典](evaluation/corpus.json) · [現代文の出典](https://github.com/UniversalDependencies/UD_Japanese-GSD/tree/8e5794fae6d25796437a64a08c497a5c870b7b09)
