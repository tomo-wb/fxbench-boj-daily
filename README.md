# fxbench-boj-daily

FXBench BOJ Daily の評価コードと実験結果を収録しています。日本銀行「外国為替市況」から USD/JPY と EUR/USD の日次入力を生成し、言語モデルの売買判断を共通の約定・採点条件で評価します。

- 評価入力は、期間名を指定して[Hugging Faceのデータセット](https://huggingface.co/datasets/tomoya-m/fxbench-boj-daily)から読み込めます。
- モデルの回答と評価結果は、[5〜7月](results/2026-may-jul/README.md)と[10〜11月](results/2026-oct-nov/README.md)の期間別にまとめています。

## インストール

Python 3.11以上。

```bash
git clone https://github.com/tomo-wb/fxbench-boj-daily
cd fxbench-boj-daily
python -m pip install -e .
```

## モデルを評価する

モデル設定ファイルに接続先とモデル名を指定します。次は Chat Completions 互換のサービスを使う `model.json` の例です。`base_url` と `model` を利用するサービスの値に置き換え、APIキーは環境変数 `MODEL_API_KEY` に設定してください。

```json
{
  "class_path": "fxbench_boj_daily.lm.TradingChatLM",
  "init_args": {
    "provider": "compatible",
    "base_url": "https://your-endpoint.example/v1",
    "api_key_env": "MODEL_API_KEY",
    "model": "your-model-id"
  }
}
```

次のコマンドは、固定したHFデータから5〜7月のドル円・数値入力を読み、40営業日分を順にモデルに渡して採点します。

```bash
python -m fxbench_boj_daily run --model-config model.json --hf-subset 2026-may-jul --pair usdjpy --condition boj-numbers --save-dir runs/my-first-run
```

- **期間**：`2026-may-jul`（40判断）または `2026-oct-nov`（35判断）。
- **通貨ペアと入力形式**：`--pair` は `usdjpy` または `eurusd`。`--condition` は数値の `boj-numbers` または画像の `boj-image`。画像条件には画像を受け取れるモデルを使います。
- **結果**：保存先の `outputs.jsonl` に各日の回答と注文、`metrics.json` に集計が入ります。実行ごとに新しい保存先を指定してください。課金は利用先の料金に従います。

SarashinaとOpenAIには [設定例](config/models/) があります。独自SDKやローカルモデルを接続する方法、モデルAPIを使わずに一連の動作を確かめる方法は[評価手順](docs/evaluation.md)を参照してください。

## 評価の仕組み

**成績は、100万円で始めた口座が期間末にいくら増減したかで測ります。** たとえば最終残高が102万円なら、その実行の損益（`netJPY`）は＋2万円です。

モデルは毎営業日、直近20営業日の価格と現在の口座状況を見て、その日から「買い持ち」「売り持ち」「持ち高なし」のどれにするかを答えます。たとえば、すでにドルを1万ドル買い持ちしているとき、再び「買い持ち」と答えればそのまま保有します。「持ち高なし」と答えればドルを売って決済します。回答には理由も含めますが、採点に使うのは選んだ持ち高です。

売買には日銀の17時のレートを基準にスプレッドと手数料を適用し、持ち高を翌日以降に持ち越すと保有コストがかかります。最後の判断の翌営業日に残った持ち高を決済し、これらの費用を反映した残高を確定します。具体的な料率やユーロドルの円換算方法は[採点の決まり](docs/evaluation.md)にまとめています。

モデルが途中で売買を判断した効果を見るため、初日に買って最後まで持った場合と、初日に売って最後まで持った場合の損益も、同じ期間・同じ費用で計算します。[比較手法の実行例](docs/evaluation.md#比較手法)では、移動平均クロスなどのルールも試せます。

## 限界と注意
- 日本銀行の外国為替市況は毎営業日17時50分ごろの公表ですが、本ベンチマークは、その値を17時に取得できたと仮定して仮想約定するシミュレーションです。
- スプレッド・手数料・保有コストは仮定です。実際の約定、スリッページ、スワップ、証拠金、ロスカットは扱いません。
- 最新のモデルには、学習時にベンチマーク内のデータが含まれている可能性があります。
- 期間は35〜40営業日と短く、局面も限られます（5〜7月はドル円が上昇、ユーロドルが下落した局面）。モデルの優劣や売買の有効性を一般化できません。
- モデルの答えには偶然のばらつきがあります。比較は複数回の実行と、ランダムの分布で行ってください。
- 原本には判断時点より後の改訂が反映されている可能性があります。期間別の取得記録と価格加工は [DATA-SOURCES.md](DATA-SOURCES.md) に記載しています。

## ライセンス

- **コード**：MIT（[LICENSE](LICENSE)）。
- **データ**：FXBenchはデータセットを非商用利用向けに配布します。日銀データの転載・複製には出所を明記し、商用目的の場合は日本銀行に事前にご相談ください。
  データ全体の条件は [DATA-SOURCES.md](DATA-SOURCES.md) と[データセットカード](https://huggingface.co/datasets/tomoya-m/fxbench-boj-daily) を参照してください。
  - 出所：日本銀行「外国為替市況」（時系列統計データ検索サイト、FM08）。


## 引用

[CITATION.cff](CITATION.cff) を参照してください（GitHub の「Cite this repository」からも取得できます）。
データを引用するときは、日本銀行の出所の明記も併せてお願いします。

## リポジトリの構成

```text
fxbench_boj_daily/   評価入力の読み込み・採点・モデルの実行・定番ルール
config/models/       モデルの設定
tests/               オフラインの単体テスト
docs/                evaluation.md（採点条件・比較手法・モデル接続）

results/             5〜7月版・10〜11月版のモデル回答と集計
```

## 貢献・問い合わせ

Issue でお知らせください。日本銀行の値の取り扱いに関する疑問は、日本銀行の利用条件を一次情報として確認してください。
