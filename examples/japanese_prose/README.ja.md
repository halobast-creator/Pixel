# 日本語の自由文補完

文章を途中まで入力すると、ローカルのPixelモデルが1文字ずつ続きを生成します。学習済みモデルで「今日は朝から雨が降って」に3文字を足すと「いる。」になります。入力書式や候補文リストは不要です。

## 使い方

Python 3.12の仮想環境で、展開したリポジトリのルートから実行します。初回の依存パッケージの取得後はオフラインで使えます。

```sh
python -m pip install .
pixel-complete --model examples/japanese_prose/model --prompt "今日は朝から雨が降って" --max-chars 3
pixel-complete --model examples/japanese_prose/model --interactive
```

対話モードは空行で終了します。既定は8文字の貪欲生成です。`--suffix-only` を付けると続きを単独で表示します。別の案を試すには `--temperature 0.7 --seed 4` のように指定できます。以下の精度は貪欲生成での測定です。

## 原文の続きをどこまで再現できたか

実在する文章から32文字を渡し、正解をモデルに見せずに8文字の続きを生成しました。表は、生成の先頭1文字・3文字・8文字が原文と完全一致した**件数**です。

| 手法 | 文学 1文字 / 192 | 文学 3文字 | 文学 8文字 | ニュース・ブログ 1文字 / 128 | 同3文字 | 同8文字 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 学習中の最頻文字「の」を反復 | 9 | 0 | 0 | 4 | 0 | 0 |
| 文字n-gram単独 | 53 | 6 | 0 | 25 | 3 | 0 |
| Pixel単独のバイト生成 | 32 | 1 | 0 | 12 | 1 | 0 |
| **配布モデル（Pixelと文字n-gramの組み合わせ）** | **48** | **3** | **0** | **27** | **0** | **0** |

配布モデルの次の1文字の一致率は文学25.0%、ニュース・ブログ21.1%です。文字n-gram単独は文学で27.6%、ニュース・ブログで19.5%でした。先頭3文字では両方の評価でn-gram単独が上回りました。文学192例で配布モデルが原文と連続で一致した長さは平均0.35文字、ニュース・ブログ128例では0.25文字です。原文と異なる自然な続きもこの採点では不正解になります。意味の自然さや入力時間の短縮は未測定です。

### 次の1文字が候補に入った件数

同じ320か所で、原文の次の1文字が文字n-gramの上位何位までに現れたかを数えました。各「上位」列は累積件数です。右端の3列は、上位32文字から選ぶ配布モデルの結果で、各行の合計が評価件数になります。

| 評価資料 | 上位1 | 上位3 | 上位8 | 上位32 | 正解を選択 | 候補内で別の文字を選択 | 正解が候補外 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 文学（192件） | 53 | 82 | 102 | 138 | 48 | 90 | 54 |
| ニュース・ブログ（128件） | 25 | 39 | 56 | 76 | 27 | 49 | 52 |

文学では、候補内に正解があっても別の文字を選んだ例が90件ありました。ニュース・ブログでは、正解が候補外だった例が52件あり、現在の32文字をどのように並べ替えても、その52件の原文は再現できません。[集計結果と使用モデルのハッシュ](evaluation/candidate_coverage.json)

### 学習と評価の分離

- 青空文庫の5作者10作品、331,676文字だけで両モデルを学習しました。別の3作者3作品（梶井基次郎・有島武郎・泉鏡花）の192か所でPixelの混合重みを0.1、0.25、0.5から選び、0.5に固定しました。次の1文字正解数、平均連続一致長、小さい重みの順で選択しました。
- 最終評価の3作品は太宰治『走れメロス』、宮沢賢治『銀河鉄道の夜』、中島敦『山月記』です。各作品の段落内から重ならない64か所を固定シードで採り、学習作品に文脈と正解の40文字全体がある箇所と、開発評価と同一の文脈を除きました。[文学の各入力・原文・生成結果](evaluation/literature.json)
- 現代日本語にはUD Japanese GSD r2.15の公式テストを使いました。543文のうち40文字以上の225文から固定シードで128文を採りました。1文1か所で、正規化した文脈を青空文庫の全16作品と照合しました。学習と重み調整には使っていません。[現代文の出典位置・採点結果](evaluation/web.json) · [データの説明とライセンス](https://universaldependencies.org/treebanks/ja_gsd/)

### モデル

PixelはUTF-8の3バイトを1画素とし、各チャネルのバイト埋め込みを足してTransformerへ入力します。幅96、2層、4ヘッド、302,592パラメータです。1作品内の文字境界から48画素ずつ取り、CPUで1,800ステップ学習しました。[学習条件・履歴](model/training.json)

文字モデルは直前0〜4文字の後続頻度をWitten–Bell補間で統合します。各ステップで上位32文字までを採り、各文字のUTF-8バイト列に対するPixelの対数確率と文字モデルの対数確率を等しい重みで足します。生成に使える文字は学習本文に現れた文字です。入力中の未知の文字はそのまま保持し、短い文脈で推測を続けます。

## 再現手順

リポジトリのルートから実行します。本文の初回取得にはネットワークを使います。下記では作業用に新しい名前のディレクトリを使います。

```sh
python -m experiments.prose_corpus --output ./prose-data
python -m experiments.train_prose --data ./prose-data --output ./prose-model
python -m experiments.evaluate_prose --data ./prose-data --bundle ./prose-model --split dev --output ./prose-dev.json --freeze-settings
python -m experiments.evaluate_prose --data ./prose-data --bundle ./prose-model --split test --dev-report ./prose-dev.json --output ./prose-test.json
python -m experiments.evaluate_web_prose --data ./prose-data --bundle ./prose-model --dev-report ./prose-dev.json --source ./ud-cache/ja_gsd-ud-test.conllu --output ./prose-web.json
```

配布モデルを再採点する場合は、本文を取得した後、最後の2コマンドで `--bundle examples/japanese_prose/model` と `--dev-report examples/japanese_prose/evaluation/dev.json` を指定できます。

配布版の候補順位表は次のコマンドで再現できます。文学は同梱の評価記録、ニュース・ブログは固定版の文IDと開始位置を使います。

```sh
python -m experiments.evaluate_candidate_coverage --source ./ud-cache/ja_gsd-ud-test.conllu --output ./candidate-coverage.json
```

青空文庫の作品は公式目録で著作権フラグが「なし」のものを選びました。原典、底本、入力者、校正者、加工手順とハッシュは目録に記録しています。UD Japanese GSDの元データはGoogle UDT 2.0由来で、UD Japanese GSD contributorsによるCC BY-SA 4.0のデータです。現代文の評価結果には文ID、位置、各手法の一致長を収録しています。[出典と加工記録](evaluation/corpus.json) · [青空文庫の取扱規準](https://www.aozora.gr.jp/guide/kijyunn.html) · [UDの固定版とクレジット](https://github.com/UniversalDependencies/UD_Japanese-GSD/tree/8e5794fae6d25796437a64a08c497a5c870b7b09)
