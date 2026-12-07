# 評価の入口（採点・モデル・定番ルール）

入力（`inputs/`）を読み、各判断でモデルに聞き、日本銀行17時の値だけで採点します。

## 採点の決まり（`fxbench_boj_daily/account.py`）

| 項目 | 内容 |
|---|---|
| 取引の大きさ | 毎回1ロット＝1万通貨（ドル円は1万ドル、ユーロドルは1万ユーロ）。固定 |
| 約定 | 判断した日の日本銀行17時の値を売値と買値の真ん中とみなし、買いは＋差の半分、売りは−差の半分 |
| 差（スプレッド） | ドル円0.2銭（0.002円）、ユーロドル0.3pips（0.00003ドル）。国内FX業者の広告の水準を仮定した値で、実際の約定を再現するものではない |
| 手数料 | 約定した取引額の0.005%（片道） |
| 保有コスト | 持ち高を持つ間、1日につき取引額の0.002%。土日も数える。持ち高の変更時・各判断日・最後に、前回からの日数ぶんを引く |
| ユーロドルの円換算 | 損益・手数料・保有コストはドルで計算し、同じ日の日本銀行ドル円17時の値で円にする（保有コストは引く日の値） |
| 決済 | 最後の判断の次の営業日（`2026-may-jul` は2026-07-06、`2026-oct-nov` は2026-11-27）の日本銀行17時の値。残っている持ち高を売値または買値側で決済 |
| 評価額 | 残高＋含み損益（今決済したときの値）−未払いの保有コスト。最後の決済の手数料は含めない |
| 証拠金・ロスカット | 扱わない（1ロットと100万円の組み合わせでは起きない） |
| モデルに見せる口座 | `balanceJPY`、`equityJPY`、`position`（side・lots・openedAt）、`previousOrder`（at・side・lots・status）。円の金額と持ち高だけで、価格は入れない |

`grossJPY` には約定の差（`spreadJPY`、参考）がすでに含まれます。`netJPY = grossJPY − commissionJPY − carryJPY`。

## 答えの形

`{"side": "long" | "short" | "flat", "reason": "..."}`。`reason` は `flat` でも必須。`lots` は付けない。
不正な答えは `runs/model-cache/<model>/invalid/` に残して1回だけ聞き直し、2回続けて不正なら止めます。

## 接続できるモデル

Chat Completions 互換のAPIにはREADMEの `provider: "compatible"` を使います。リクエストには `model` と `messages` を送り、モデルは指示に従って `side` と `reason` を含むJSONを返します。認証キーは設定の `api_key_env` で指定した環境変数から読みます。

別のAPI形式やローカル推論を使う場合は、Pythonパッケージでモデルアダプターを登録できます。クラスのコンストラクターは設定の `init_args` を受け取り、`generate_chat_response(messages)` が応答本文を `.text` に持つオブジェクトを返します。数値条件のユーザー入力は文字列、画像条件ではテキストとPNGのdata URLを含むコンテンツ配列です。

アダプター側の `pyproject.toml` に登録します。

```toml
[project.entry-points."fxbench_boj_daily.models"]
my_model = "my_package.adapter:Model"
```

そのパッケージを同じ環境にインストールし、モデル設定を `{"class_path":"my_model","init_args":{}}` として、READMEと同じ `run` コマンドを実行します。

## 入力の読み込み

- ローカル：期間別の配布フォルダ（`decisions.parquet` と `rates/`）または作業用フォルダ（`inputs/` と `rates/`）を指定します。Parquetを読む場合は `pip install -e .` を使います。
- Hugging Face：`hf_repo`（既定 `tomoya-m/fxbench-boj-daily`）と `hf_revision`（タグまたはコミットのハッシュ。`main` は不可）。
  CLIでは `--hf-subset 2026-may-jul` または `--hf-subset 2026-oct-nov` で期間を選択します。指定した期間の表とレートを取得し、画像は表に保存したPNGを使用します。
- どちらも、`inputs/build.json` → 条件の `manifest.json` → 各JSON・PNG、`rates/*.csv` を SHA-256 で照合してから使います。
  `build_sha256` を渡すと `inputs/build.json` のハッシュも固定できます。

## モデルを走らせる（`run`）

Windows では `PYTHONUTF8=1` を付けて実行してください。`pip install -e .`が必要です。
全判断日（`2026-may-jul` は40回、`2026-oct-nov` は35回）の判断は、毎回モデルの前の答えで口座が変わるため、順番に進める自前の実装です。

```powershell
python -m fxbench_boj_daily run --pair usdjpy --condition boj-numbers --advice calm `
    --hf-revision b1f3feaac9e094ca6b2bb1e52d9fc6627b955cfb --hf-subset 2026-may-jul --model-config config/models/gpt-5-mini-2025-08-07.json `
    --save-dir runs/usdjpy-numbers-calm-gpt-5-mini-r1
```

- `--pair`：`usdjpy` / `eurusd`。`--condition`：`boj-numbers`（数字）/ `boj-image`（画像）。`--advice`：`none`（一言なし）/ `calm`。
- データ：`--root`（`raw/ rates/ inputs/` を含むローカルのフォルダ）または `--hf-revision <タグかコミットのハッシュ>`（`main` は不可）。
- モデル：`config/models/` に4つ（`sarashina3.2-mini-thinking`、`sarashina3.2v-nano-thinking`（`max_completion_tokens` 8192）、
  `gpt-5-mini-2025-08-07`、`gpt-6.2-sol`）。
- 保存先：`--save-dir`（`metrics.json`、`outputs.jsonl`、`run.json`、各依頼の記録 `journal/`）。**回ごとに新しい保存先を指定してください。**
  `outputs.jsonl` がある保存先は拒否します。記録（`journal/`）は保存先の中にあるので、別の保存先なら必ず新しく聞き直します。
- APIキーは環境変数 `OPENAI_API_KEY`、`SARASHINA_API_KEY`（対話端末では入力も可）。
- 外部のモデルAPIを使わずに試す場合は、READMEの手順で固定版を取得してから次を実行します（PowerShell）。

```powershell
'{"class_path":"fxbench_boj_daily.fake_lm.ScriptedLM","init_args":{"sides":["long","flat"]}}' | Set-Content -Encoding ascii scripted.json
python -m fxbench_boj_daily run --pair usdjpy --condition boj-numbers --advice none --root dataset/2026-oct-nov --model-config scripted.json --save-dir runs/scripted-oct-nov
```
- 不正な答えは `journal/invalid/` に残して1回だけ聞き直し、2回続けて不正なら止めます。

### 口座の損益を見せる版（`--account-pnl`）

口座に次の2つを足す版です。付けない場合（既定）は上の「モデルに見せる口座」のとおりです。

| 項目 | 内容 |
|---|---|
| `positionPnlJPY` | 今の持ち高を今決済したときの損益（円）。持ち高がなければ0 |
| `realizedPnlJPY` | これまでに決済した取引の損益の合計（円） |

どちらも、売買の差（スプレッド）は含み、手数料と保有コストは引く前の値です（`equityJPY` は引いた後の値）。
保存済みの入力は変えず、指示文の口座の説明の一文だけを実行時に差し替えます。採点は変わりません（同じ答えなら同じ成績）。
`run.json` と `outputs.jsonl` の `accountPnl` に使ったかどうかを記録します。

## 比較手法

モデルと同じ日に同じ約定条件で取引したとき、単純な売買ルールではどんな成績になるかを比較します。各ルールが毎日指定するのは、その日から保有する持ち高（買い・売り・なし）です。同じ持ち高を続ける日は売買しません。手数料、保有コスト、最終日の自動決済はモデル評価と共通です。

**比較基準は買い持ちと売り持ちの2つです。** 初日に1ロット買って最後に売る場合と、初日に1ロット売って最後に買い戻す場合を別々に採点します。どちらも途中で持ち高を変えません。

他の比較手法として移動平均・RSI・ボリンジャーバンドを使用できます。、この3系統の売買ルールは為替市場の先行研究でも検証されているためです。

- **移動平均クロス（傾向の持続）**：最近の平均が長期の平均を上回るとき、上昇傾向が続くと仮定します。Brockらは[1992年の研究](https://doi.org/10.1111/j.1540-6261.1992.tb04681.x)で、株価指数を対象に移動平均ルールを検証しています。FXBenchはドル円・ユーロドルの日足を対象に、期間を5日と20日に設定しています。
- **RSI逆張り（反転）**：最近の値上がり幅と値下がり幅の偏りを[Wilderが1978年の著書で示したRSI](https://books.google.com/books?vid=ISBN0894590278)で測り、一方向への動きが強い場面で反転を見込みます。FXBenchの売買条件は14日RSIの30・70で仕掛け、50を決済の目安とします。
- **ボリンジャーバンド順張り（変動幅からの抜け出し）**：普段の値動きに比べて大きく動いた方向に勢いが続くと仮定します。Bollingerは[自身の解説（第9・11則）](https://www.bollingerbands.com/bollinger-band-rules)で、終値がバンドの外に出ることを、まず動きの継続を示すシグナルと説明しています。FXBenchは20日・上下2標準偏差を使い、保有後に平均へ戻ったときの決済条件を加えています。

| ルール | 毎日の判断 |
|---|---|
| 移動平均クロス | 17時のレートの直近5営業日平均が20営業日平均を上回れば買い、それ以外は売り。短期の平均が長期の平均の上にある間は買い持ちを続ける。 |
| RSIの逆張り | 値上がり幅と値下がり幅から求める14日RSIが30未満なら買い、70超なら売り。新しい売買条件が出ず、買い持ちで50以上、売り持ちで50以下に戻れば決済する。それ以外は持ち高を維持する。 |
| ボリンジャーバンドの順張り | 当日を含む20営業日の終値の平均から上下に標準偏差2つ分の境界を置く。終値が上限を超えれば買い、下限を割れば売り。新しい売買条件が出ず、買い持ちで平均以下、売り持ちで平均以上に戻れば決済する。それ以外は持ち高を維持する。 |

HFの期間フォルダを手元に取得し、次のコマンドで買い持ち・売り持ちと3手法をまとめて試せます。モデルAPIは使いません。

```bash
hf download tomoya-m/fxbench-boj-daily --repo-type dataset --revision b1f3feaac9e094ca6b2bb1e52d9fc6627b955cfb --local-dir dataset --include "2026-may-jul/*"
python -m fxbench_boj_daily baselines --root dataset/2026-may-jul --examples
```

掲載結果の `summary.json` には、実験で採点した全ルールとランダム比較も収録しています。「毎日くじ」は毎日、買い・売り・持ち高なしから等確率で選びます。「3割の日だけ変更」は初日に同じくじを引き、翌日以降は30%の確率で引き直します。モデルより損益が低かった試行数が `below`、同額が `equal` です。全条件を再計算する場合は、上のコマンドの `--examples` を `--runs 400` に替えます。

## テスト

```powershell
python -m unittest discover -s tests -v
```

手計算の小さな例（損益・費用・円換算）、全判断日の回数、決済日、口座欄の中身、改ざん検出、Hugging Face のモック、
偽のモデルによる `run` 経由の8条件・CLI 実行、損益の項目、定番ルール・ランダムの8条件を確認します。
