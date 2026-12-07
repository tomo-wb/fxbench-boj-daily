import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fxbench_boj_daily.experiment import (DAILY_RANDOM, aggregate, execute_group, format_yen, main, permutation,
                                          public_reason, require_environment_keys, write_overview)


class ExperimentTests(unittest.TestCase):
    def test_rounded_zero_does_not_imply_a_profit_or_loss(self):
        for net in (0, 49, -49):
            self.assertEqual(format_yen(net), '±0')

    def test_fresh_refuses_existing_results_before_any_download_or_api(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / 'results'
            old.mkdir()
            (old / 'summary.json').write_text('old result')
            with patch('sys.argv', ['experiment', '--fresh', '--work', str(root / 'work'), '--results', str(old)]), \
                    patch('fxbench_boj_daily.experiment.require_environment_keys'), \
                    patch('fxbench_boj_daily.experiment.open_condition') as download:
                with self.assertRaisesRegex(ValueError, 'empty work and result'):
                    main()
                download.assert_not_called()
            self.assertEqual((old / 'summary.json').read_text(), 'old result')

    def test_batch_rejects_missing_and_unresolved_credentials(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'FXBENCH_OPENAI_API_KEY'):
                require_environment_keys()
        with patch.dict('os.environ', dict(SARASHINA_API_KEY='{{secret:EXAMPLE}}', FXBENCH_OPENAI_API_KEY='example'), clear=True):
            with self.assertRaisesRegex(ValueError, 'SARASHINA_API_KEY'):
                require_environment_keys()

    def test_exact_permutation(self):
        self.assertEqual(permutation([1, 1, 1], [2, 2, 2])['pValue'], .1)
        self.assertEqual(permutation([1, 1, 1], [1, 1, 1])['pValue'], 1)

    def test_nano_replacement_limit_and_resume(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(work=Path(tmp), config=Path(tmp), revision='pinned')
            group = ('nano', 'model', 'usdjpy', 'boj-image', 'none')
            with patch('fxbench_boj_daily.experiment.run', side_effect=ValueError('Two invalid replies')) as call:
                _, result = execute_group(args, group)
                self.assertEqual(call.call_count, 8)
                self.assertEqual(result['stopped'], 8)
                execute_group(args, group)
                self.assertEqual(call.call_count, 8)

    def test_saved_run_from_other_revision_is_refused_without_api(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'mini-usdjpy-boj-numbers-none' / 'attempt-1'
            folder.mkdir(parents=True)
            (folder / 'run.json').write_text(json.dumps(dict(dataset=dict(source=dict(revision='old')),
                                                            model=dict(model='model'))))
            args = SimpleNamespace(work=root, config=root, revision='new')
            with patch('fxbench_boj_daily.experiment.run') as call:
                with self.assertRaisesRegex(ValueError, 'Saved run'):
                    execute_group(args, ('mini', 'model', 'usdjpy', 'boj-numbers', 'none'))
                call.assert_not_called()

    def test_saved_run_from_other_subset_is_refused_without_api(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'mini-usdjpy-boj-numbers-none' / 'attempt-1'
            folder.mkdir(parents=True)
            (folder / 'run.json').write_text(json.dumps(dict(dataset=dict(source=dict(revision='same', subset='old')))))
            args = SimpleNamespace(work=root, config=root, revision='same', subset='2026-may-jul')
            with patch('fxbench_boj_daily.experiment.run') as call:
                with self.assertRaisesRegex(ValueError, 'Saved run'):
                    execute_group(args, ('mini', 'model', 'usdjpy', 'boj-numbers', 'none'))
                call.assert_not_called()

    def test_export_omits_account_observation_and_preserves_original_reason(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'private' / 'replicate'
            folder.mkdir(parents=True)
            (folder / 'run.json').write_text(json.dumps(dict(dataset=dict(source=dict(revision='pinned')))))
            (folder / 'metrics.json').write_text(json.dumps(dict(netJPY=123, tradeCount=0, decisionCount=1)))
            original_reason = '残高 balanceJPY=1,000,000円、equityJPY=1000100、損益+100.50円。\n  レート157.12円。'
            (folder / 'outputs.jsonl').write_text(json.dumps(dict(at='date', inputSha256='hash',
                action=dict(side='flat'), response=json.dumps(dict(side='flat', reason=original_reason)),
                observation=dict(account=dict(balanceJPY=1000)))) + '\n')
            args = SimpleNamespace(work=root / 'private', results=root / 'results', revision='pinned')
            groups = {'mini-usdjpy-boj-numbers-none': dict(model='m', pair='usdjpy', condition='boj-numbers',
                       advice='none', successes=['replicate'], stopped=0),
                      'mini-usdjpy-boj-numbers-calm': dict(model='m', pair='usdjpy', condition='boj-numbers',
                       advice='calm', successes=[], stopped=0)}
            baselines = {'usdjpy': dict(rules={
                '買って持ち続ける': dict(netJPY=300, tradeCount=1, sides='l'),
                'MACD（12,26,9）': dict(netJPY=600, tradeCount=1, sides='l')},
                random={DAILY_RANDOM: dict(netJPY=[-1, 123, 124], runs=3, meanNetJPY=82,
                          seeds='0..2', positiveShare=2/3, meanTrades=1)})}
            self.assertEqual(aggregate(args, groups, baselines), 1)
            answer = next((args.results / 'answers').glob('*.json')).read_text(encoding='utf-8')
            self.assertEqual(json.loads(answer), [dict(at='date', inputSha256='hash', side='flat', reason=original_reason)])
            summary = json.loads((args.results / 'summary.json').read_text(encoding='utf-8'))
            self.assertEqual(summary['decisionsPerRun'], 1)
            self.assertEqual(summary['totalDecisions'], 1)
            record = summary['groups']['mini-usdjpy-boj-numbers-none']['replicates'][0]
            self.assertEqual(record['randomPosition'][DAILY_RANDOM], dict(below=1, equal=1, total=3))
            self.assertEqual(record['netJPY'], 123)
            self.assertEqual(summary['groups']['mini-usdjpy-boj-numbers-none']['meanNetJPY'], 123)
            self.assertEqual(summary['pairs']['usdjpy']['meanNetJPY'], 123)
            self.assertEqual(summary['baselines']['usdjpy']['rules']['買って持ち続ける']['netJPY'], 300)
            self.assertNotIn('netJPY', summary['baselines']['usdjpy']['rules']['MACD（12,26,9）'])
            self.assertEqual(summary['baselines']['usdjpy']['random'][DAILY_RANDOM]['meanNetJPY'], 82)
            write_overview(args.results)
            overview = (args.results / 'README.md').read_text(encoding='utf-8')
            self.assertIn('1/72', overview)
            self.assertIn('未集計', overview)
            args.revision = 'different'
            (args.results / 'summary.json').write_text('old published result')
            with self.assertRaisesRegex(ValueError, 'aggregation source'):
                aggregate(args, groups, baselines)
            self.assertEqual((args.results / 'summary.json').read_text(), 'old published result')

    def test_profit_means_are_per_condition_and_per_pair_not_sums(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(work=Path(tmp) / 'work', results=Path(tmp) / 'results', revision='pinned')
            groups = {}
            for advice, nets in [('none', [-1200, 500, 1000]), ('calm', [200, 500, 800])]:
                key = 'mini-usdjpy-boj-numbers-' + advice
                successes = []
                for index, net in enumerate(nets, 1):
                    folder = args.work / key / str(index)
                    folder.mkdir(parents=True)
                    (folder / 'run.json').write_text(json.dumps(dict(dataset=dict(source=dict(revision='pinned')))))
                    (folder / 'metrics.json').write_text(json.dumps(dict(netJPY=net, tradeCount=0, decisionCount=1)))
                    (folder / 'outputs.jsonl').write_text(json.dumps(dict(at='date', inputSha256='hash',
                        action=dict(side='flat'), response=json.dumps(dict(side='flat', reason='test')))) + '\n')
                    successes.append(str(folder.relative_to(args.work)))
                groups[key] = dict(model='m', pair='usdjpy', condition='boj-numbers', advice=advice,
                                   successes=successes, stopped=0)
            aggregate(args, groups, {'usdjpy': dict(rules={}, random={})})
            summary = json.loads((args.results / 'summary.json').read_text(encoding='utf-8'))
            none = summary['groups']['mini-usdjpy-boj-numbers-none']
            self.assertEqual([r['netJPY'] for r in none['replicates']], [-1200, 500, 1000])
            self.assertEqual((none['meanNetJPY'], none['minNetJPY'], none['maxNetJPY']), (100, -1200, 1000))
            self.assertEqual(summary['pairs']['usdjpy'],
                             dict(completed=6, meanNetJPY=300, minNetJPY=-1200, maxNetJPY=1000))
            write_overview(args.results)
            text = (args.results / 'README.md').read_text(encoding='utf-8')
            self.assertIn('＋100（−1,200〜＋1,000）', text)
            self.assertIn('ペア・期間ごと36回の平均', text)
            self.assertIn('1つの口座の利益ではありません', text)


if __name__ == '__main__':
    unittest.main()
