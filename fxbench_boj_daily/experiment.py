"""Pinned 72-run experiment; raw accounts stay in a private work directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import statistics

from .dataset import open_condition
from .rules import EXAMPLE_RULES, run_baselines
from .run import run

REVISION = 'b1f3feaac9e094ca6b2bb1e52d9fc6627b955cfb'
MODELS = {
    'mini': ('sarashina3.2-mini-thinking', ('boj-numbers',)),
    'nano': ('sarashina3.2v-nano-thinking', ('boj-image',)),
    'gpt5': ('gpt-5-mini-2025-08-07', ('boj-numbers', 'boj-image')),
    'gpt6': ('gpt-6.2-sol', ('boj-numbers', 'boj-image')),
}
DAILY_RANDOM = 'ランダム（毎日くじ）'
COMPARISONS = (
    ('買い持ち（初日に買い、最後まで保有）', '買って持ち続ける'),
    ('売り持ち（初日に売り、最後まで保有）', '売って持ち続ける'),
    ('移動平均クロス（5日×20日）', '移動平均クロス 5日×20日'),
    ('RSI逆張り（14日、30/70）', 'RSI逆張り（14日、30/70）'),
    ('ボリンジャー順張り（20日±2σ）', 'ボリンジャー順張り（20日±2σ）'),
)


def net_statistics(nets):
    return dict(meanNetJPY=statistics.mean(nets) if nets else None,
                minNetJPY=min(nets) if nets else None, maxNetJPY=max(nets) if nets else None)


def require_environment_keys():
    """A batch must never fall back to an interactive credential prompt in a worker."""
    missing = [name for name in ('SARASHINA_API_KEY', 'FXBENCH_OPENAI_API_KEY')
               if not os.environ.get(name, '').strip()
               or os.environ[name].strip().startswith('{{secret:')]
    if missing:
        raise ValueError('Missing batch environment variables: ' + ', '.join(missing))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def permutation(a, b):
    """Exact two-sided difference-of-means test, all C(6,3)=20 allocations."""
    values = a + b
    observed = statistics.mean(b) - statistics.mean(a)
    differences = []
    for indices in combinations(range(len(values)), len(a)):
        group = set(indices)
        differences.append(statistics.mean(v for i, v in enumerate(values) if i not in group)
                           - statistics.mean(values[i] for i in indices))
    return dict(direction='increase' if observed > 0 else 'decrease' if observed < 0 else 'equal',
                pValue=sum(abs(d) >= abs(observed) - 1e-8 for d in differences) / len(differences),
                allocations=len(differences))


def public_reason(reason):
    """Publish the original model reason, including approved account amounts."""
    return reason


def describe(metrics, sides, random):
    net = metrics['netJPY']
    return dict(outcome='win' if net > 0 else 'loss' if net < 0 else 'draw',
                tradeCount=metrics['tradeCount'],
                positionShare={s: sides.count(s) / len(sides) for s in ('long', 'short', 'flat')},
                randomPosition={name: dict(below=sum(v < net for v in r['netJPY']),
                                          equal=sum(v == net for v in r['netJPY']), total=r['runs'])
                                for name, r in random.items()})


def execute_group(args, group):
    label, model, pair, condition, advice = group
    key = f'{label}-{pair}-{condition}-{advice}'
    folder = args.work / key
    successes, stopped = [], 0
    # Three valid replicates plus at most five replacement runs per nano condition.
    for attempt in range(1, 9 if label == 'nano' else 4):
        destination = folder / f'attempt-{attempt}'
        failure = destination / 'stopped.json'
        if failure.exists():
            stopped += 1
            continue
        if not (destination / 'run.json').exists():
            try:
                run(pair, condition, advice, args.config / f'{model}.json', destination,
                    hf_revision=args.revision, hf_subset=getattr(args, 'subset', None))
            except ValueError as error:
                if label != 'nano' or not str(error).startswith('Two invalid replies'):
                    raise
                write(failure, dict(errorType='invalid-or-incomplete-reply'))
                stopped += 1
                print(f'{key}: stopped attempt {attempt}', flush=True)
                continue
        saved = json.loads((destination / 'run.json').read_text(encoding='utf-8'))
        if (saved['dataset']['source'].get('revision') != args.revision
                or (getattr(args, 'subset', None) is not None
                    and saved['dataset']['source'].get('subset') != args.subset)
                or saved['model']['model'] != model
                or (saved['pair'], saved['condition'], saved['advice']) != (pair, condition, advice)):
            raise ValueError('Saved run does not match this experiment')
        successes.append(destination)
        print(f'{key}: valid {len(successes)}/3', flush=True)
        if len(successes) == 3:
            break
    return key, dict(model=model, pair=pair, condition=condition, advice=advice,
                     successes=[str(p.relative_to(args.work)) for p in successes], stopped=stopped)


def aggregate(args, groups, baselines):
    # Validate all source records before writing anything, including offline re-aggregation.
    for group in groups.values():
        for relative in group['successes']:
            saved = json.loads((args.work / relative / 'run.json').read_text(encoding='utf-8'))
            source = saved['dataset']['source']
            if (source.get('revision') != args.revision
                    or (getattr(args, 'subset', None) is not None and source.get('subset') != args.subset)):
                raise ValueError('Saved run does not match the aggregation source')
    summaries, private, pair_nets = {}, {}, {}
    decision_counts, total_decisions = set(), 0
    for key, group in groups.items():
        records, nets = [], []
        for replicate, relative in enumerate(group['successes'], 1):
            folder = args.work / relative
            metrics = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
            outputs = [json.loads(line) for line in (folder / 'outputs.jsonl').read_text(encoding='utf-8').splitlines()]
            if len(outputs) != metrics['decisionCount']:
                raise ValueError('Saved decision count does not match the outputs')
            decision_counts.add(len(outputs))
            total_decisions += len(outputs)
            nets.append(metrics['netJPY'])
            records.append(dict(describe(metrics, [o['action']['side'] for o in outputs],
                                         baselines[group['pair']]['random']), netJPY=metrics['netJPY']))
            answers = [dict(at=o['at'], inputSha256=o['inputSha256'], side=o['action']['side'],
                            reason=public_reason(json.loads(o['response'])['reason'])) for o in outputs]
            write(args.results / 'answers' / f'{key}-r{replicate}.json', answers)
        private[key] = nets
        pair_nets.setdefault(group['pair'], []).extend(nets)
        summaries[key] = dict(**{k: v for k, v in group.items() if k != 'successes'},
                              **net_statistics(nets),
                              completed=len(records), wins=sum(r['outcome'] == 'win' for r in records),
                              losses=sum(r['outcome'] == 'loss' for r in records),
                              draws=sum(r['outcome'] == 'draw' for r in records), replicates=records,
                              meanTrades=statistics.mean(r['tradeCount'] for r in records) if records else None,
                              meanPositionShare={s: statistics.mean(r['positionShare'][s] for r in records)
                                                 for s in ('long', 'short', 'flat')} if records else None)
    calm = {}
    for key in groups:
        if key.endswith('-none'):
            other = key[:-4] + 'calm'
            if len(private[key]) == len(private[other]) == 3:
                calm[key[:-5]] = permutation(private[key], private[other])
    public_baselines = {}
    for pair, result in baselines.items():
        public_baselines[pair] = dict(
            rules={name: describe(m, [{'l': 'long', 's': 'short', 'f': 'flat'}[c] for c in m['sides']], result['random'])
                   for name, m in result['rules'].items()},
            random={name: {k: r[k] for k in ('runs', 'seeds', 'positiveShare', 'meanTrades')}
                    for name, r in result['random'].items()})
        for name in EXAMPLE_RULES:
            if name in result['rules']:
                public_baselines[pair]['rules'][name]['netJPY'] = result['rules'][name]['netJPY']
        if DAILY_RANDOM in result['random']:
            public_baselines[pair]['random'][DAILY_RANDOM]['meanNetJPY'] = result['random'][DAILY_RANDOM]['meanNetJPY']
    if len(decision_counts) > 1:
        raise ValueError('An experiment must use one decision calendar')
    write(args.results / 'summary.json', dict(revision=args.revision, subset=getattr(args, 'subset', None),
                                            decisionsPerRun=next(iter(decision_counts), None), totalDecisions=total_decisions,
                                            pairs={pair: dict(completed=len(nets), **net_statistics(nets))
                                                   for pair, nets in pair_nets.items()},
                                            groups=summaries, calm=calm, baselines=public_baselines))
    return sum(len(g['successes']) for g in groups.values())


def format_yen(value):
    if value is None:
        return '未集計'
    rounded = int(round(value / 100.0)) * 100
    if rounded == 0:
        return '±0'
    return f'{rounded:+,}'.replace('+', '＋').replace('-', '−')


def format_net_range(record):
    if record.get('meanNetJPY') is None:
        return '未集計'
    return (f"{format_yen(record['meanNetJPY'])}（{format_yen(record['minNetJPY'])}"
            f"〜{format_yen(record['maxNetJPY'])}）")


def write_overview(results):
    """Human-readable net-profit overview, generated from the actual summary."""
    summary = json.loads((results / 'summary.json').read_text(encoding='utf-8'))
    groups = summary['groups']
    completed = sum(g['completed'] for g in groups.values())
    stopped = sum(g['stopped'] for g in groups.values())
    lines = ['# 日銀日次版の実験結果', '',
             f"入力の固定コミット：`{summary['revision']}`。サブセット：`{summary.get('subset') or 'auto'}`。", '',
             f'成功実行数は{completed}/72本、停止した試行は{stopped}回です。各条件は3本ずつ実行します。', '',
             '| モデル | ペア | 入力 | 一言なし 平均損益（円）（最小〜最大） | calm 平均損益（円）（最小〜最大） | 損益差の方向 | p値 |',
             '|---|---|---|---|---|---|---|']
    if summary.get('decisionsPerRun') is not None:
        lines[5:5] = [f"1本あたり{summary['decisionsPerRun']}判断、合計{summary['totalDecisions']}判断です。", '']
    for key, group in groups.items():
        if not key.endswith('-none'):
            continue
        calm_key = key[:-4] + 'calm'
        if calm_key not in groups:
            continue
        other = groups[calm_key]
        test = summary['calm'].get(key[:-5])
        direction = {'increase': '増加', 'decrease': '減少', 'equal': '同じ'}[test['direction']] if test else '未集計'
        p_value = f"{test['pValue']:g}" if test else '未集計'
        kind = {'boj-numbers': '数字', 'boj-image': '画像'}[group['condition']]
        pair = {'usdjpy': 'USD/JPY', 'eurusd': 'EUR/USD'}[group['pair']]
        left, right = format_net_range(group), format_net_range(other)
        lines.append(f"| {group['model']} | {pair} | {kind} | {left} | {right} | {direction} | {p_value} |")
    pairs = summary.get('pairs', {})
    lines.extend(['', '### 最終損益の読み方と比較対象（円・100円単位に丸め）', '',
                  '損益は、100万円で始めて1ロット（1万通貨）で売買した口座の、手数料・保有コストを引いた期間末の増減（`netJPY`）です。',
                  '表の「平均」は**条件ごとの3回の平均**（かっこ内は3回の最小〜最大）です。72回の損益を足し合わせたものではなく、1つの口座の利益ではありません。', '',
                  '比較表のモデル平均は、**ペア・期間ごと36回の平均**です。両ペアや両期間の損益を1口座分として合算しません。', '',
                  '| 比較 | USD/JPY | EUR/USD |', '|---|---:|---:|'])
    pair_order = ('usdjpy', 'eurusd')
    mean_label = ('モデル全36回の平均（最小〜最大）' if all(pairs.get(p, {}).get('completed') == 36 for p in pair_order)
                  else 'モデル実行済み分の平均（最小〜最大）')
    lines.append('| ' + ' | '.join([mean_label] + [format_net_range(pairs.get(p, {})) for p in pair_order]) + ' |')
    for label, rule in COMPARISONS:
        values = [summary['baselines'].get(p, {}).get('rules', {}).get(rule, {}).get('netJPY') for p in pair_order]
        lines.append('| ' + ' | '.join([label] + [format_yen(v) for v in values]) + ' |')
    random_values = [summary['baselines'].get(p, {}).get('random', {}).get(DAILY_RANDOM, {}).get('meanNetJPY')
                     for p in pair_order]
    lines.append('| ' + ' | '.join(['ランダム毎日くじ400回の平均'] + [format_yen(v) for v in random_values]) + ' |')
    lines.extend(['', '値の根拠は公開の `summary.json` です。各回の `netJPY`、条件3回の平均・最小最大、ペア・期間36回の平均・最小最大、比較手法とランダムの値を収録しています。EUR/USDの損益は同日のUSD/JPY（日本銀行17時）で円換算しています。'])
    lines.extend(['', '## 集計の定義', '',
                  '各ルールがどの値動きで買い・売りを選ぶかは、[比較手法の売買条件](../../docs/evaluation.md#比較手法)で確認できます。', '',
                  '- `answers/` は判断日時・入力ハッシュ・方向・理由です。モデルの出力であり、投資助言ではありません。',
                  '- `summary.json` は円損益、損益の符号（wins/losses/draws）、停止回数、各回と平均の持ち方の割合・取引数、ランダムとの位置、定番ルール、calm検定です。',
                  '- `summary.json` の符号は手数料・保有コストを引いた最終損益が正か負かの区別で、上の表の主指標は円損益です。取引数は建てて決済した取引の数で、最後の自動決済を含みます。',
                  '- ランダムは毎日くじと3割の日だけ変更の2種、各400回です。belowはモデルより損益が低い件数、equalは同額の件数です。',
                  '- calmは一言なし3本とcalm3本の最終損益の平均差を、全20割当で比較する両側並べ替え検定です。',
                  '- 3対3で最小p値は0.1です。多重比較補正は行わず、小標本で効果を断定しません。',
                  '- 理由文はモデルの原文のまま公開し、途中経過の口座残高・評価額・損益等の金額も含みます。円損益の集計はsummaryとREADMEに掲載し、口座観測全体・呼び出し記録は非公開で保持します。',
                  '', '出所：日本銀行「外国為替市況」（時系列統計データ検索サイト、FM08）。',
                  '利用条件とAPIのクレジット文は、リポジトリのDATA-SOURCES.mdおよびHFデータセットカードを参照してください。',
                  'この結果の生成は、HFへの掲載・push・公開を行いません。', ''])
    (results / 'README.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('config/models'))
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--subset', choices=('2026-may-jul', '2026-oct-nov'), help='HF subset (auto-detect when omitted)')
    parser.add_argument('--fresh', action='store_true', help='Refuse nonempty work and result directories')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--aggregate-only', action='store_true', help='Rebuild public results without API calls')
    args = parser.parse_args()
    if args.aggregate_only:
        groups = json.loads((args.work / 'experiment.json').read_text(encoding='utf-8'))
        baselines = json.loads((args.work / 'baselines.json').read_text(encoding='utf-8'))
        count = aggregate(args, groups, baselines)
        write_overview(args.results)
        print(f'Aggregated: {count}/72', flush=True)
        return
    if not 1 <= args.workers <= 24:
        parser.error('--workers must be between 1 and 24')
    require_environment_keys()
    if args.fresh:
        for folder in (args.work, args.results):
            if folder.exists() and any(folder.iterdir()):
                raise ValueError('A fresh experiment requires empty work and result directories')
    # Download and verify all eight conditions before any paid request.
    data = [open_condition(p, c, a, hf_revision=args.revision, hf_subset=args.subset)
            for p in ('usdjpy', 'eurusd') for c in ('boj-numbers', 'boj-image') for a in ('none', 'calm')]
    baselines = {p: run_baselines(next(d.root for d in data if d.pair == p), p, 400)
                 for p in ('usdjpy', 'eurusd')}
    write(args.work / 'baselines.json', baselines)
    groups = [(label, model, p, c, a) for label, (model, conditions) in MODELS.items()
              for p in ('usdjpy', 'eurusd') for c in conditions for a in ('none', 'calm')]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        completed = dict(pool.map(lambda g: execute_group(args, g), groups))
    write(args.work / 'experiment.json', completed)
    count = aggregate(args, completed, baselines)
    write_overview(args.results)
    print(f'Completed: {count}/72', flush=True)
    if count != 72:
        raise SystemExit('Incomplete experiment: replacement limit reached')


if __name__ == '__main__':
    main()
