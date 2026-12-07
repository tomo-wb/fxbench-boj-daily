"""Run one condition with one model: ask at every decision, score on BOJ 17:00 values, save the record."""
import importlib
from importlib.metadata import entry_points
import json
from pathlib import Path

from .dataset import HF_REPO, open_condition
from .evaluate import evaluate_condition

MODEL_CLASSES = ('fxbench_boj_daily.lm.TradingChatLM', 'fxbench_boj_daily.fake_lm.ScriptedLM')


def load_model(config_path, journal_directory):
    """Build a model from a config such as config/models/*.json ({"class_path": ..., "init_args": {...}}).

    The journal of every request goes to `journal_directory` (default: inside the run's save directory,
    so a repeated run never silently reuses saved answers)."""
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    class_path = config['class_path']
    if class_path in MODEL_CLASSES:
        module, _, name = class_path.rpartition('.')
        factory = getattr(importlib.import_module(module), name)
    else:
        plugins = list(entry_points(group='fxbench_boj_daily.models', name=class_path))
        if len(plugins) != 1:
            raise ValueError(f'Unsupported or ambiguous model adapter: {class_path}')
        factory = plugins[0].load()
    arguments = dict(config.get('init_args', {}))
    if class_path == 'fxbench_boj_daily.lm.TradingChatLM':
        arguments['journal_directory'] = str(journal_directory)
    return factory(**arguments), config


def run(pair, condition, advice, model_config, save_dir, *, directory=None, hf_repo=HF_REPO, hf_revision=None,
        build_sha256=None, account_pnl=False, journal_directory=None, hf_subset=None):
    save = Path(save_dir)
    if (save / 'outputs.jsonl').exists():
        raise ValueError(f'{save} already holds a run; use a new save directory for every run')
    save.mkdir(parents=True, exist_ok=True)
    model, config = load_model(model_config, journal_directory or save / 'journal')
    data = open_condition(pair, condition, advice, directory=directory, hf_repo=hf_repo, hf_revision=hf_revision,
                          build_sha256=build_sha256, hf_subset=hf_subset)
    metrics, outputs = evaluate_condition(model, data, account_pnl)
    (save / 'outputs.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in outputs),
                                        encoding='utf-8')
    (save / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    record = dict(pair=pair, condition=condition, advice=advice, accountPnl=account_pnl,
                  model=dict(config.get('init_args', {}), classPath=config['class_path']),
                  dataset=outputs[-1]['terminal']['dataset'])
    record['model'].pop('journal_directory', None)
    (save / 'run.json').write_text(json.dumps(record, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return metrics, outputs
