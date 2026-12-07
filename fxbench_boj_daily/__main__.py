import argparse
import json
from pathlib import Path

from .dataset import PAIRS
from .dataset import HF_SUBSETS
from .dataset import DEFAULT_REVISION


def main():
    parser = argparse.ArgumentParser(description='Evaluate chat models on the daily FX benchmark')
    sub = parser.add_subparsers(dest='command', required=True)
    base = sub.add_parser('baselines', help='Classic rules and random baselines on the BOJ-priced account (no API)')
    base.add_argument('--root', type=Path, default=Path('.'))
    base.add_argument('--runs', type=int, default=400, help='random runs per baseline')
    base.add_argument('--examples', action='store_true', help='score buy-and-hold and sell-and-hold plus the moving-average crossover, RSI reversal and Bollinger breakout')
    base.add_argument('--out', type=Path, help='write the full result (JSON) here')
    play = sub.add_parser('run', help='Ask one model at every decision of one condition and score it (calls the model API)')
    play.add_argument('--pair', choices=PAIRS, required=True)
    play.add_argument('--condition', choices=('boj-numbers', 'boj-image'), required=True)
    play.add_argument('--advice', choices=('none', 'calm'), default='none')
    play.add_argument('--model-config', type=Path, required=True, help='e.g. config/models/gpt-5-mini-2025-08-07.json')
    play.add_argument('--save-dir', type=Path, required=True, help='a new directory for every run')
    play.add_argument('--root', type=Path, help='use a local dataset instead of the default pinned HF dataset')
    play.add_argument('--hf-revision', help='tag or commit hash of the Hugging Face dataset (main is refused)')
    play.add_argument('--hf-repo', default='tomoya-m/fxbench-boj-daily')
    play.add_argument('--hf-subset', choices=HF_SUBSETS, help='period to read from the pinned HF dataset')
    play.add_argument('--build-sha256', help='pin inputs/build.json')
    play.add_argument('--account-pnl', action='store_true',
                      help='also show positionPnlJPY and realizedPnlJPY in the account (spec variant)')
    play.add_argument('--journal-directory', type=Path, help='default: <save-dir>/journal')
    args = parser.parse_args()
    if args.command == 'run':
        from .run import run
        if args.root and args.hf_revision:
            parser.error('--root and --hf-revision are mutually exclusive')
        if args.root and args.hf_subset:
            parser.error('--hf-subset cannot be combined with --root')
        if not args.root and not args.hf_revision:
            args.hf_revision = DEFAULT_REVISION
            args.hf_subset = args.hf_subset or HF_SUBSETS[0]
        metrics, _ = run(args.pair, args.condition, args.advice, args.model_config, args.save_dir,
                         directory=args.root, hf_repo=args.hf_repo, hf_revision=args.hf_revision, hf_subset=args.hf_subset,
                         build_sha256=args.build_sha256, account_pnl=args.account_pnl,
                         journal_directory=args.journal_directory)
        print(json.dumps(metrics, ensure_ascii=False, indent=1))
    elif args.command == 'baselines':
        from .rules import format_table, run_baselines
        results = [run_baselines(args.root, pair, args.runs, examples=args.examples) for pair in PAIRS]
        for result in results:
            print(format_table(result))
        if args.out:
            args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
