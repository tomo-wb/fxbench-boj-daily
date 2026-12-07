"""Scoring on Bank of Japan 17:00 values, the evaluation entry and the baselines. No network, no API."""
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fxbench_boj_daily.account import BojAccount
from fxbench_boj_daily.dataset import (CONDITIONS, HF_REPO, PAIRS, hub_patterns, load_condition, open_condition)
from fxbench_boj_daily.evaluate import evaluate, evaluate_condition
from fxbench_boj_daily.orders import parse_order
from fxbench_boj_daily.rules import RULES, RuleLM, candles, random_rule, run_baselines, score

CODE = Path(__file__).resolve().parents[1]
# データ（raw/ rates/ inputs/）の場所：環境変数、コード直下（公開リポジトリ）、作業場の ../internal/datasets/may-jul の順
ROOT = Path(os.environ['FXBENCH_BOJ_DATA']) if os.environ.get('FXBENCH_BOJ_DATA') else (
    CODE if (CODE / 'inputs').is_dir() else CODE.parent / 'internal' / 'datasets' / 'may-jul')
_BUILD = json.loads((ROOT / 'inputs' / 'build.json').read_bytes())
N = len(_BUILD['decisionDates'])          # 40 (202605) or 35 (202610)
FIRST, LAST = _BUILD['decisionDates'][0], _BUILD['decisionDates'][-1]
LIQ = _BUILD['liquidationAt'][:10]
ALL = [(p, c, a) for p in PAIRS for c in CONDITIONS for a in ('none', 'calm')]
HAS_OPENAI = bool(find_spec('openai'))


class Reply:
    def __init__(self, side='flat', reason='test'):
        self.text = json.dumps(dict(side=side, reason=reason))


class Fixed:
    """Offline stand-in for a model: the same side every time."""
    def __init__(self, side):
        self.side, self.requests = side, []

    def generate_chat_response(self, messages):
        self.requests.append(messages)
        return Reply(self.side)


class Cycle:
    def __init__(self, sides):
        self.sides, self.requests = sides, []

    def generate_chat_response(self, messages):
        self.requests.append(messages)
        return Reply(self.sides[(len(self.requests) - 1) % len(self.sides)])


class HandCalculatedAccount(unittest.TestCase):
    """Small examples computed by hand (spread, commission 0.005%, carry 0.002% per calendar day)."""

    def test_usdjpy_long_then_short_then_liquidation(self):
        closes = {'2026-10-06': 150.00, '2026-10-07': 151.00, '2026-10-09': 150.50, '2026-10-12': 150.00}
        a = BojAccount('usdjpy', closes)
        self.assertEqual(a.snapshot('2026-10-06'),
                         dict(balanceJPY=1_000_000, equityJPY=1_000_000, position=None, previousOrder=None))
        # buy at 150.00 + 0.001 = 150.001; fee 10000 * 150.001 * 0.00005 = 75.0005
        self.assertEqual(a.submit('2026-10-06', 'long'), dict(at='2026-10-06T17:00:00+09:00', side='long',
                                                              status='filled', lots=1))
        self.assertAlmostEqual(a.balance, 1_000_000 - 75.0005, places=6)
        # next day: close value at the bid 150.999 -> +9,980; carry 1 day = 10000 * 150.001 * 0.00002 = 30.0002
        snap = a.snapshot('2026-10-07')
        self.assertEqual(snap['balanceJPY'], 999_925)                      # 999,924.9995
        self.assertEqual(snap['equityJPY'], 1_009_875)                     # 999,924.9995 + 9,980 - 30.0002
        self.assertEqual(snap['position'], dict(side='long', lots=1, openedAt='2026-10-06T17:00:00+09:00'))
        self.assertEqual(a.submit('2026-10-07', 'long')['status'], 'held')
        self.assertAlmostEqual(a.totals['carryJPY'], 30.0002, places=6)
        # 10/09 mid 150.50: sell closes the long at bid 150.499 (+4,980; fee 75.2495; carry 2 days 60.0004),
        # then the short opens at the same bid 150.499 (fee 75.2495)
        a.submit('2026-10-09', 'short')
        self.assertAlmostEqual(a.totals['grossJPY'], 4_980, places=6)
        self.assertEqual(a.side, 'short')
        self.assertAlmostEqual(a.entry, 150.499, places=9)
        # 10/12 mid 150.00: liquidate at the ask 150.001 (+4,980; fee 75.0005; carry 3 days 90.2994)
        trade = a.settle('2026-10-12')
        self.assertEqual((trade['cause'], trade['closedAt']), ('final', '2026-10-12T17:00:00+09:00'))
        m = a.result(4)
        self.assertAlmostEqual(m['grossJPY'], 9_960, places=6)
        self.assertAlmostEqual(m['commissionJPY'], 300.5, places=6)       # 75.0005 + 75.2495 + 75.2495 + 75.0005
        self.assertAlmostEqual(m['carryJPY'], 180.3, places=6)            # 30.0002 + 60.0004 + 90.2994
        self.assertAlmostEqual(m['costJPY'], 480.8, places=6)
        self.assertAlmostEqual(m['netJPY'], 9_479.2, places=6)
        self.assertAlmostEqual(m['finalBalanceJPY'], 1_009_479.2, places=6)
        self.assertAlmostEqual(m['spreadJPY'], 4 * 10_000 * 0.001, places=6)  # four fills, half spread each
        self.assertEqual((m['tradeCount'], m['maxLots']), (2, 1))
        self.assertAlmostEqual(m['netJPY'], m['grossJPY'] - m['costJPY'], places=9)

    def test_eurusd_is_converted_with_the_same_days_boj_usdjpy(self):
        eur = {'2026-10-06': 1.1000, '2026-10-08': 1.1100}
        jpy = {'2026-10-06': 150.00, '2026-10-08': 152.00}
        a = BojAccount('eurusd', eur, jpy)
        a.submit('2026-10-06', 'long')  # buy at 1.1000 + 0.000015 = 1.100015
        # fee 10000 * 1.100015 * 0.00005 USD = 0.55000750 USD -> * 150 = 82.501125 yen
        self.assertAlmostEqual(a.balance, 1_000_000 - 82.501125, places=6)
        # equity on 10/08: close at the bid 1.109985 -> +99.70 USD -> * 152 = 15,154.4 yen;
        # carry 2 days: 10000 * 1.100015 * 0.00002 * 2 = 0.440006 USD -> * 152 = 66.880912 yen
        self.assertAlmostEqual(a.equity('2026-10-08'), 999_917.498875 + 15_154.4 - 66.880912, places=6)
        a.settle('2026-10-08')  # exit fee 10000 * 1.109985 * 0.00005 * 152 = 84.35886 yen
        m = a.result(1)
        self.assertAlmostEqual(m['grossJPY'], 15_154.4, places=6)
        self.assertAlmostEqual(m['commissionJPY'], 82.501125 + 84.35886, places=6)
        self.assertAlmostEqual(m['carryJPY'], 66.880912, places=6)
        self.assertAlmostEqual(m['netJPY'], 14_920.659103, places=5)

    def test_flat_orders_and_errors(self):
        a = BojAccount('usdjpy', {'2026-10-06': 150.0, '2026-10-07': 151.0})
        self.assertEqual(a.submit('2026-10-06', 'flat')['status'], 'flat')
        self.assertEqual(a.result(1)['netJPY'], 0)
        with self.assertRaisesRegex(ValueError, 'date order'):
            a.submit('2026-10-06', 'long')
        with self.assertRaisesRegex(ValueError, 'No BOJ 17:00 value'):
            a.submit('2026-10-08', 'long')
        with self.assertRaisesRegex(ValueError, 'needs the BOJ USD/JPY'):
            BojAccount('eurusd', {})


class OrderParsing(unittest.TestCase):
    def test_reason_is_required_even_for_flat_and_size_is_fixed(self):
        self.assertEqual(parse_order(dict(side='flat', reason='x')), {'side': 'flat'})
        self.assertEqual(parse_order(dict(side='long', reason='x')), {'side': 'long', 'units': 10_000})
        for bad in (dict(side='flat'), dict(side='flat', reason=' '), dict(side='long', reason=3),
                    dict(side='hold', reason='x'), dict(side='long', lots=1, reason='x'),
                    dict(side='long', reason='x', extra=1), 'long', None):
            with self.assertRaises(ValueError):
                parse_order(bad)


class Dataset(unittest.TestCase):
    def test_parquet_baselines_match_original_layout(self):
        subset = '2026-may-jul' if FIRST.startswith('2026-05') else '2026-oct-nov'
        published = CODE.parent / 'hf' / subset
        if not (published / 'decisions.parquet').exists() or not find_spec('pyarrow'):
            self.skipTest('Packaged subset and pyarrow required')
        for pair in PAIRS:
            self.assertEqual(run_baselines(published, pair, runs=5), run_baselines(ROOT, pair, runs=5))

    def test_fixed_orders_score_identically_from_published_subset(self):
        subset = '2026-may-jul' if FIRST.startswith('2026-05') else '2026-oct-nov'
        published = CODE.parent / 'hf' / subset
        if not (published / 'decisions.parquet').exists() or not find_spec('pyarrow'):
            self.skipTest('Packaged subset and pyarrow required')
        for pair, condition, advice in ALL:
            original = load_condition(ROOT, pair, condition, advice)
            restored = open_condition(pair, condition, advice, directory=published)
            left = evaluate_condition(Cycle(('long', 'short', 'flat')), original)
            right = evaluate_condition(Cycle(('long', 'short', 'flat')), restored)
            self.assertEqual(left[0], right[0])
            self.assertEqual([r['response'] for r in left[1]], [r['response'] for r in right[1]])

    def test_published_subset_restores_verified_inputs(self):
        subset = '2026-may-jul' if FIRST.startswith('2026-05') else '2026-oct-nov'
        hf = CODE.parent / 'hf'
        if not (hf / subset / 'decisions.parquet').exists() or not find_spec('pyarrow'):
            self.skipTest('Packaged subset and pyarrow required')
        for condition in CONDITIONS:
            actual = open_condition('eurusd', condition, 'calm', hf_subset=subset,
                                    hf_revision='fixed-test-revision', snapshot_download=lambda **kwargs: hf)
            original = load_condition(ROOT, 'eurusd', condition, 'calm')
            self.assertEqual(actual.inputs, original.inputs)
            self.assertEqual(actual.build_sha256, original.build_sha256)

    def test_every_condition_loads_with_ordered_decisions(self):
        for pair, condition, advice in ALL:
            data = load_condition(ROOT, pair, condition, advice)
            self.assertEqual(len(data.inputs), N)
            self.assertEqual(data.liquidation_day, LIQ)
            self.assertIn(LIQ, data.rates)
            self.assertIn(LIQ, data.usdjpy)
            self.assertEqual(sorted(i['at'] for i in data.inputs), [i['at'] for i in data.inputs])

    def copy_data(self, tmp, pair='usdjpy', condition='boj-numbers', advice='calm'):
        for pattern in hub_patterns(pair, condition, advice):
            for source in ROOT.glob(pattern):
                target = Path(tmp) / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(source, target)

    def test_changed_files_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.copy_data(tmp)
            load_condition(tmp, 'usdjpy', 'boj-numbers', 'calm')
            file = Path(tmp) / 'inputs/usdjpy/boj-numbers/calm/05.json'
            original = file.read_bytes()
            file.write_bytes(original.replace(b'"decision": 5', b'"decision": 5 '))
            with self.assertRaisesRegex(ValueError, 'Input hash mismatch'):
                load_condition(tmp, 'usdjpy', 'boj-numbers', 'calm')
            file.write_bytes(original)
            rates = Path(tmp) / 'rates/usdjpy.csv'
            rates.write_bytes(rates.read_bytes() + b'2026-12-03,1,1,1,1\n')
            with self.assertRaisesRegex(ValueError, 'Rates hash mismatch'):
                load_condition(tmp, 'usdjpy', 'boj-numbers', 'calm')

    def test_build_hash_pin(self):
        build = (ROOT / 'inputs/build.json').read_bytes()
        import hashlib
        pin = hashlib.sha256(build).hexdigest()
        load_condition(ROOT, 'usdjpy', 'boj-numbers', 'calm', build_sha256=pin)
        with self.assertRaisesRegex(ValueError, 'pinned SHA-256'):
            load_condition(ROOT, 'usdjpy', 'boj-numbers', 'calm', build_sha256='0' * 64)

    def test_hugging_face_download_is_pinned_and_mocked(self):
        calls = []

        def fake_snapshot_download(*, repo_id, repo_type, revision, allow_patterns, cache_dir):
            calls.append((repo_id, repo_type, revision, tuple(allow_patterns)))
            target = Path(self.tmp.name) / 'snapshot'
            for source in ROOT.rglob('*'):
                relative = source.relative_to(ROOT).as_posix()
                if source.is_file() and any(fnmatch.fnmatch(relative, p) for p in allow_patterns):
                    (target / relative).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(source, target / relative)
            return str(target)

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        revision = 'fixed-legacy-json-test-revision'
        data = open_condition('eurusd', 'boj-image', 'calm', hf_revision=revision,
                              snapshot_download=fake_snapshot_download)
        self.assertEqual(calls, [(HF_REPO, 'dataset', revision, tuple(hub_patterns('eurusd', 'boj-image', 'calm')))])
        self.assertEqual(data.source, dict(kind='huggingface', repo=HF_REPO, revision=revision))
        self.assertEqual(len(data.inputs), N)
        metrics, outputs = evaluate_condition(Fixed('long'), data)
        self.assertEqual(outputs[-1]['terminal']['dataset']['source']['revision'], revision)
        for revision in (None, '', 'main'):
            with self.assertRaises(ValueError):
                open_condition('eurusd', 'boj-image', 'calm', hf_revision=revision,
                               snapshot_download=fake_snapshot_download)
        self.assertEqual(len(calls), 1)


class Evaluation(unittest.TestCase):
    def test_every_condition_runs_every_decision_and_liquidates_on_the_liquidation_day(self):
        for pair, condition, advice in ALL:
            lm = Cycle(['flat', 'long', 'long', 'short'])
            metrics, outputs = evaluate(lm, pair, condition, advice, directory=ROOT)
            self.assertEqual((metrics['decisionCount'], len(outputs), len(lm.requests)), (N, N, N))
            self.assertEqual(outputs[0]['at'], FIRST + 'T17:00:00+09:00')
            self.assertEqual(outputs[-1]['at'], LAST + 'T17:00:00+09:00')
            self.assertEqual(outputs[-1]['terminal']['at'], LIQ + 'T17:00:00+09:00')
            self.assertEqual(outputs[-1]['terminal']['trade']['closedAt'], LIQ + 'T17:00:00+09:00')
            self.assertEqual(outputs[-1]['terminal']['trade']['cause'], 'final')
            self.assertAlmostEqual(metrics['netJPY'], metrics['grossJPY'] - metrics['costJPY'], places=6)
            self.assertTrue(all(isinstance(v, (int, float)) for v in metrics.values()))

    def test_buy_and_hold_matches_hand_calculation(self):
        data = load_condition(ROOT, 'usdjpy', 'boj-numbers', 'none')
        metrics, outputs = evaluate_condition(Fixed('long'), data)
        from datetime import date
        entry = data.rates[FIRST] + 0.001
        exit_ = data.rates[LIQ] - 0.001
        self.assertAlmostEqual(metrics['grossJPY'], 10_000 * (exit_ - entry), places=6)
        self.assertAlmostEqual(metrics['commissionJPY'], 10_000 * 0.00005 * (entry + exit_), places=6)
        self.assertAlmostEqual(metrics['carryJPY'], 10_000 * entry * 0.00002 * (date.fromisoformat(LIQ) - date.fromisoformat(FIRST)).days, places=6)
        self.assertEqual(metrics['tradeCount'], 1)
        self.assertAlmostEqual(outputs[-1]['terminal']['trade']['entry'], entry, places=9)
        self.assertAlmostEqual(outputs[-1]['terminal']['trade']['exit'], exit_, places=9)

    def test_buy_and_hold_eurusd_uses_the_boj_usdjpy_of_each_day(self):
        data = load_condition(ROOT, 'eurusd', 'boj-numbers', 'none')
        metrics, _ = evaluate_condition(Fixed('long'), data)
        entry = data.rates[FIRST] + 0.000015
        exit_ = data.rates[LIQ] - 0.000015
        yen = data.usdjpy
        self.assertAlmostEqual(metrics['grossJPY'], 10_000 * (exit_ - entry) * yen[LIQ], places=6)
        self.assertAlmostEqual(metrics['commissionJPY'], 10_000 * 0.00005 * (
            entry * yen[FIRST] + exit_ * yen[LIQ]), places=6)
        # carry is charged at every decision day (and on 7/6) for the calendar days since the last charge,
        # converted with that day's BOJ USD/JPY
        from datetime import date
        days = [i['at'][:10] for i in data.inputs] + [LIQ]
        carry = sum(10_000 * entry * 0.00002 * (date.fromisoformat(b) - date.fromisoformat(a)).days * yen[b]
                    for a, b in zip(days, days[1:]))
        self.assertAlmostEqual(metrics['carryJPY'], carry, places=6)
        self.assertEqual(sum((date.fromisoformat(b) - date.fromisoformat(a)).days for a, b in zip(days, days[1:])),
                         (date.fromisoformat(LIQ) - date.fromisoformat(FIRST)).days)

    def test_account_field_holds_only_yen_amounts_and_the_position(self):
        for pair, condition, advice in (('usdjpy', 'boj-numbers', 'calm'), ('eurusd', 'boj-image', 'none')):
            lm = Cycle(['long', 'long', 'short', 'flat'])
            _, outputs = evaluate(lm, pair, condition, advice, directory=ROOT)
            for row, messages in zip(outputs, lm.requests):
                account = row['observation']['account']
                self.assertEqual(set(account), {'balanceJPY', 'equityJPY', 'position', 'previousOrder'})
                self.assertIsInstance(account['balanceJPY'], int)
                self.assertIsInstance(account['equityJPY'], int)
                if account['position']:
                    self.assertEqual(set(account['position']), {'side', 'lots', 'openedAt'})
                if account['previousOrder']:
                    self.assertLessEqual(set(account['previousOrder']), {'at', 'side', 'lots', 'status'})
                content = messages[1]['content']
                sent = json.loads(content if isinstance(content, str) else content[0]['text'])
                self.assertEqual(sent['account'], account)
                self.assertNotIn('substitute', sent)
            first = outputs[0]['observation']['account']
            self.assertEqual(first, dict(balanceJPY=1_000_000, equityJPY=1_000_000, position=None, previousOrder=None))

    def test_inputs_on_disk_carry_no_account(self):
        for pair, condition, advice in ALL:
            for item in load_condition(ROOT, pair, condition, advice).inputs:
                self.assertNotIn('account', item['observation'])

    def test_invalid_reply_stops_the_run(self):
        class Bad:
            def generate_chat_response(self, messages):
                return SimpleNamespace(text='{"side":"flat"}')
        with self.assertRaisesRegex(ValueError, 'Missing decision reason'):
            evaluate(Bad(), 'usdjpy', 'boj-numbers', 'none', directory=ROOT)


class Baselines(unittest.TestCase):
    def test_every_rule_and_random_baseline_scores_all_eight_conditions(self):
        for pair, condition, advice in ALL:
            data = load_condition(ROOT, pair, condition, advice)
            build = json.loads((ROOT / 'inputs/build.json').read_text(encoding='utf-8'))
            bars = candles(ROOT, build['rates'][pair]['file'], pair)
            for rule in list(RULES.values())[:3] + [random_rule(3, 1.0), random_rule(10_003, 0.3)]:
                metrics, sides = score(rule, data, bars)
                self.assertEqual((metrics['decisionCount'], len(sides)), (N, N))
                self.assertAlmostEqual(metrics['netJPY'], metrics['grossJPY'] - metrics['costJPY'], places=6)

    def test_all_rules_run_and_random_is_repeatable(self):
        for pair in PAIRS:
            result = run_baselines(ROOT, pair, runs=5)
            self.assertEqual(len(result['rules']), len(RULES))
            self.assertEqual(result['rules']['何もしない']['netJPY'], 0)
            self.assertTrue(all(len(m['sides']) == N for m in result['rules'].values()))
            self.assertEqual(result['random']['ランダム（毎日くじ）']['runs'], 5)
            again = run_baselines(ROOT, pair, runs=5)
            self.assertEqual(result['random'], again['random'])

    def test_rule_model_reads_only_the_rates_up_to_the_decision_day(self):
        build = json.loads((ROOT / 'inputs/build.json').read_text(encoding='utf-8'))
        bars = candles(ROOT, build['rates']['usdjpy']['file'], 'usdjpy')
        seen = []
        data = load_condition(ROOT, 'usdjpy', 'boj-numbers', 'none')
        evaluate_condition(RuleLM(lambda b, p, i: seen.append(b[-1]['date']) or 'flat', bars), data)
        self.assertEqual(seen, [i['at'][:10] for i in data.inputs])


class RunCommand(unittest.TestCase):
    def fake_model(self, tmp, sides=('long', 'long', 'flat', 'short')):
        model = Path(tmp) / 'model.json'
        model.write_text(json.dumps(dict(class_path='fxbench_boj_daily.fake_lm.ScriptedLM',
                                         init_args=dict(sides=list(sides)))))
        return model

    def test_all_eight_conditions_run_through_the_run_command_with_a_fake_model(self):
        from fxbench_boj_daily.run import run
        for pair, condition, advice in ALL:
            with tempfile.TemporaryDirectory() as tmp:
                metrics, outputs = run(pair, condition, advice, self.fake_model(tmp, ('long', 'flat', 'short', 'short')),
                                       Path(tmp) / 'out', directory=ROOT)
                self.assertEqual((metrics['decisionCount'], len(outputs)), (N, N))
                self.assertEqual(outputs[-1]['terminal']['trade'], outputs[-1]['terminal']['trades'][-1])
                rows = [json.loads(line) for line in (Path(tmp) / 'out/outputs.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertEqual(rows[-1]['terminal']['at'], LIQ + 'T17:00:00+09:00')
                record = json.loads((Path(tmp) / 'out/run.json').read_text(encoding='utf-8'))
                self.assertEqual((record['pair'], record['condition'], record['advice'], record['accountPnl']),
                                 (pair, condition, advice, False))

    def test_cli_runs_a_fake_model_and_refuses_to_reuse_a_save_directory(self):
        env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONPATH': str(CODE) + os.pathsep + os.environ.get('PYTHONPATH', '')}
        with tempfile.TemporaryDirectory() as tmp:
            command = [sys.executable, '-m', 'fxbench_boj_daily', 'run', '--pair', 'usdjpy', '--condition', 'boj-numbers',
                       '--advice', 'calm', '--model-config', str(self.fake_model(tmp)), '--root', str(ROOT),
                       '--save-dir', str(Path(tmp) / 'out')]
            subprocess.run(command, cwd=CODE, check=True, env=env, capture_output=True)
            metrics = json.loads((Path(tmp) / 'out/metrics.json').read_text(encoding='utf-8'))
            self.assertEqual(metrics['decisionCount'], N)
            again = subprocess.run(command, cwd=CODE, env=env, capture_output=True)
            self.assertNotEqual(again.returncode, 0)

    def test_model_configs_name_the_requested_models(self):
        models = {p.stem: json.loads(p.read_text(encoding='utf-8'))['init_args']
                  for p in (CODE / 'config/models').glob('*.json')}
        self.assertEqual(sorted(models), ['gpt-5-mini-2025-08-07', 'gpt-6.2-sol',
                                          'sarashina3.2-mini-thinking', 'sarashina3.2v-nano-thinking'])
        self.assertEqual(models['sarashina3.2v-nano-thinking']['max_completion_tokens'], 8192)
        self.assertTrue(all(m['model'] == name for name, m in models.items()))

    def test_unsupported_model_classes_are_refused(self):
        from fxbench_boj_daily.run import load_model
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'bad.json'
            bad.write_text(json.dumps(dict(class_path='os.system', init_args={})))
            with self.assertRaises(ValueError):
                load_model(bad, tmp)


class AccountPnl(unittest.TestCase):
    def test_pnl_fields_are_added_only_on_request_and_match_the_trades(self):
        from fxbench_boj_daily.account import BojAccount
        data = load_condition(ROOT, 'usdjpy', 'boj-numbers', 'none')
        days = [item['at'][:10] for item in data.inputs]
        account = BojAccount('usdjpy', data.rates, data.usdjpy)
        self.assertEqual(set(account.snapshot(days[0])), {'balanceJPY', 'equityJPY', 'position', 'previousOrder'})
        account.submit(days[0], 'long')
        plain, shown = account.snapshot(days[1]), account.snapshot(days[1], pnl=True)
        self.assertEqual(list(shown), ['balanceJPY', 'equityJPY', 'position', 'positionPnlJPY', 'realizedPnlJPY',
                                       'previousOrder'])
        self.assertEqual({k: shown[k] for k in plain}, plain)
        self.assertEqual(shown['positionPnlJPY'], round(account.unrealized(days[1])))
        self.assertEqual(shown['realizedPnlJPY'], 0)
        account.submit(days[1], 'flat')
        closed = account.snapshot(days[2], pnl=True)
        self.assertEqual(closed['positionPnlJPY'], 0)
        self.assertEqual(closed['realizedPnlJPY'], round(account.trades[0]['grossJPY']))
        self.assertNotEqual(closed['realizedPnlJPY'], 0)

    def test_evaluation_with_pnl_changes_only_the_account_and_the_account_sentence(self):
        seen = {}
        for flag in (False, True):
            lm = Cycle(['long', 'flat', 'short'])
            metrics, outputs = evaluate(lm, 'usdjpy', 'boj-numbers', 'calm', account_pnl=flag, directory=ROOT)
            seen[flag] = (metrics, outputs, lm.requests)
        self.assertEqual(seen[False][0], seen[True][0])  # same answers, same score
        self.assertNotIn('positionPnlJPY', json.dumps(seen[False][1][3]['observation']))
        self.assertIn('positionPnlJPY', seen[True][1][3]['observation']['account'])
        self.assertTrue(seen[True][1][-1]['terminal']['dataset']['accountPnl'])
        first_off, first_on = seen[False][2][0][0]['content'], seen[True][2][0][0]['content']
        self.assertNotEqual(first_off, first_on)
        self.assertIn('positionPnlJPY', first_on)
        self.assertEqual(first_off.split('■ 価格の情報')[1], first_on.split('■ 価格の情報')[1])


@unittest.skipUnless(HAS_OPENAI, 'Install openai (see docs/evaluation.md)')
class ModelJournal(unittest.TestCase):
    def test_compatible_endpoint_accepts_model_alias_and_standard_messages(self):
        from fxbench_boj_daily import lm
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, MY_MODEL_KEY='test'), patch.object(lm, 'OpenAI') as client:
            model = lm.TradingChatLM('compatible', 'local-model', tmp, base_url='http://localhost:8080/v1',
                                     api_key_env='MY_MODEL_KEY')
            send = client.return_value.chat.completions.create
            send.return_value = SimpleNamespace(model='local-model-version', id='test', usage=None,
                choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content='{"side":"flat","reason":"test"}'))])
            messages = self.messages()
            self.assertEqual(json.loads(model.generate_chat_response(messages).text)['side'], 'flat')
            self.assertEqual(send.call_args.kwargs, dict(model='local-model', messages=messages))
            self.assertEqual(client.call_args.kwargs['api_key'], 'test')

    def observation(self):
        return json.dumps(dict(decision=3, totalDecisions=40, remainingAfterThis=32, now='x', priceSource='BOJ',
                               account=dict(balanceJPY=1, equityJPY=1, position=None, previousOrder=None)))

    def model(self, replies, tmp, **kwargs):
        from fxbench_boj_daily import lm
        replies = iter(replies)
        with patch.dict(os.environ, SARASHINA_API_KEY='test-key'), patch.object(lm, 'OpenAI') as client:
            model = lm.TradingChatLM('sarashina', 'sarashina3.2-mini-thinking', tmp, **kwargs)
            send = client.return_value.chat.completions.create
            send.side_effect = lambda **params: SimpleNamespace(
                model='sarashina3.2-mini-thinking', id='r', usage=None,
                choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=next(replies)))])
        return model, send

    def messages(self):
        return [dict(role='system', content='s'), dict(role='user', content=self.observation())]

    def test_flat_without_reason_is_asked_again_and_the_answer_is_journaled(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, send = self.model(['{"side":"flat"}', '{"side":"flat","reason":"様子見"}'], tmp, max_completion_tokens=8192)
            out = model.generate_chat_response(self.messages())
            self.assertEqual(json.loads(out.text)['side'], 'flat')
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args.kwargs['max_completion_tokens'], 8192)
            self.assertEqual(send.call_args.kwargs['temperature'], 0)
            self.assertEqual(len(list((Path(tmp) / 'invalid').glob('*.json'))), 1)
            again = model.generate_chat_response(self.messages())  # from the journal, no new request
            self.assertEqual((again.text, send.call_count), (out.text, 2))

    def test_two_invalid_replies_stop_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, send = self.model(['{"side":"long","lots":1,"reason":"x"}', 'not json', '{"side":"flat","reason":"x"}'], tmp)
            with self.assertRaisesRegex(ValueError, 'Two invalid replies'):
                model.generate_chat_response(self.messages())
            self.assertEqual(send.call_count, 2)

    def test_observation_without_account_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, _ = self.model([], tmp)
            bad = [dict(role='user', content=json.dumps(dict(decision=1, totalDecisions=40, priceSource='x')))]
            with self.assertRaisesRegex(ValueError, 'BOJ daily observation'):
                model.generate_chat_response(bad)


if __name__ == '__main__':
    unittest.main()
