"""Read one input condition from a local dataset folder or a pinned Hugging Face revision.

Every file is checked against SHA-256 values: inputs/build.json -> condition manifest -> each JSON/PNG,
and the rate tables against the hashes recorded in the manifest and build.json."""
import base64
import csv
import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REVISION = 'b1f3feaac9e094ca6b2bb1e52d9fc6627b955cfb'
HF_REPO = 'tomoya-m/fxbench-boj-daily'
HF_SUBSETS = ('2026-may-jul', '2026-oct-nov')
PAIRS = ('usdjpy', 'eurusd')
CONDITIONS = ('boj-numbers', 'boj-image')
ADVICE = ('none', 'calm')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_build(root):
    """Build metadata from either the original JSON layout or a published subset."""
    root = Path(root)
    if (root / 'inputs/build.json').is_file():
        return read_json(root / 'inputs/build.json')
    import pyarrow.parquet as pq
    return json.loads(pq.read_schema(root / 'decisions.parquet').metadata[b'inputs/build.json'])


def load_rates(path):
    """{date: BOJ 17:00 value} from a rates table (the values are read as written, not rounded)."""
    with open(path, encoding='utf-8', newline='') as f:
        return {row['date']: float(row['boj_1700']) for row in csv.DictReader(f)}


def load_rate_rows(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


@dataclass
class Condition:
    pair: str
    condition: str
    advice: str
    manifest: dict
    inputs: list          # dicts: at, system, observation, image, imageData, fileSha256
    rates: dict           # {date: 17:00 value} of the pair
    usdjpy: dict          # {date: 17:00 value} of USD/JPY (the yen conversion for EUR/USD)
    root: Path
    manifest_sha256: str
    build_sha256: str
    source: dict          # where the data came from (folder or Hugging Face revision)

    @property
    def liquidation_day(self):
        return self.manifest['liquidationAt'][:10]


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def load_condition(root, pair, condition, advice, *, build_sha256=None, source=None):
    """Load and verify `inputs/<pair>/<condition>/<advice>` under `root`.

    build_sha256: optional SHA-256 of inputs/build.json to pin the whole dataset version."""
    _check(pair in PAIRS and condition in CONDITIONS and advice in ADVICE, f'Unknown condition: {pair}/{condition}/{advice}')
    root = Path(root)
    build_bytes = (root / 'inputs' / 'build.json').read_bytes()
    build = json.loads(build_bytes)
    build_hash = sha256(build_bytes)
    if build_sha256 is not None:
        _check(build_hash == build_sha256, 'inputs/build.json does not match the pinned SHA-256')
    folder = root / 'inputs' / pair / condition / advice
    relative = f'inputs/{pair}/{condition}/{advice}/manifest.json'
    manifest_bytes = (folder / 'manifest.json').read_bytes()
    manifest_hash = sha256(manifest_bytes)
    _check(build['conditions'].get(relative) == manifest_hash, f'Manifest hash mismatch: {relative}')
    manifest = json.loads(manifest_bytes)
    _check((manifest['pair'], manifest['condition'], manifest['advice']) == (pair, condition, advice),
           'Manifest does not describe the requested condition')
    _check(manifest['sizing'] == 'fixed', 'Only fixed one-lot inputs are supported')
    _check(manifest['liquidationAt'] == build['liquidationAt'], 'Liquidation time differs from build.json')
    _check(manifest['rawSha256'] == build['rawSha256'][pair], 'Raw snapshot hash differs from build.json')
    for name in {pair, 'usdjpy'}:
        table = root / build['rates'][name]['file']
        _check(sha256(table.read_bytes()) == build['rates'][name]['sha256'], f'Rates hash mismatch: {name}')
    _check(manifest['ratesSha256'] == build['rates'][pair]['sha256'], 'Rates hash differs from build.json')
    decisions = manifest['decisions']
    total = len(build['decisionDates'])
    _check(total > 0 and len(decisions) == total and build['decisionDates'] == sorted(set(build['decisionDates'])),
           f'Expected {total} ordered decisions, got {len(decisions)}')
    inputs = []
    for number, record in enumerate(decisions, 1):
        _check(record['decision'] == number, 'Decisions are not numbered in order')
        raw = (folder / record['file']).read_bytes()
        _check(sha256(raw) == record['fileSha256'], f"Input hash mismatch: {record['file']}")
        item = json.loads(raw)
        image = None
        if record['image']:
            png = (folder / record['image']).read_bytes()
            _check(sha256(png) == record['imageSha256'], f"Image hash mismatch: {record['image']}")
            image = 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')
        _check(item['at'] == record['at'] and item['image'] == record['image']
               and item['observation']['decision'] == number
               and item['observation']['totalDecisions'] == total
               and item['at'][:10] == build['decisionDates'][number - 1], f"Unexpected input: {record['file']}")
        _check('account' not in item['observation'], 'Inputs must not carry an account')
        inputs.append(dict(item, imageData=image, fileSha256=record['fileSha256']))
    rates = load_rates(root / build['rates'][pair]['file'])
    usdjpy = rates if pair == 'usdjpy' else load_rates(root / build['rates']['usdjpy']['file'])
    for table in (rates, usdjpy):
        missing = [d for d in build['decisionDates'] + [manifest['liquidationAt'][:10]] if d not in table]
        _check(not missing, f'Rates are missing {missing}')
    _check(manifest['liquidationAt'][:10] > build['decisionDates'][-1], 'Liquidation must come after the last decision')
    return Condition(pair, condition, advice, manifest, inputs, rates, usdjpy, root, manifest_hash, build_hash,
                     source or dict(kind='directory', path=root.name))


def hub_patterns(pair, condition, advice):
    return ['inputs/build.json', f'inputs/{pair}/{condition}/{advice}/*', f'rates/{pair}.csv', 'rates/usdjpy.csv']


def download_from_hub(repo_id, revision, pair, condition, advice, *, snapshot_download=None, cache_dir=None):
    """Fetch just the files of one condition at a fixed revision (a tag or a commit hash)."""
    if not revision or not str(revision).strip():
        raise ValueError('A Hugging Face revision (tag or commit hash) is required; branch names are not pinned')
    if revision in ('main', 'master'):
        raise ValueError('Use a tag or commit hash, not a moving branch')
    if snapshot_download is None:
        from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=repo_id, repo_type='dataset', revision=revision,
                             allow_patterns=hub_patterns(pair, condition, advice), cache_dir=cache_dir)
    return Path(path)


def open_condition(pair, condition, advice, *, directory=None, hf_repo=HF_REPO, hf_revision=None, hf_subset=None,
                   build_sha256=None, snapshot_download=None, cache_dir=None):
    """A local folder when `directory` is given, otherwise the Hugging Face dataset at `hf_revision`."""
    if directory:
        if (Path(directory) / "decisions.parquet").is_file():
            return load_published_condition(Path(directory), pair, condition, advice, build_sha256,
                                            dict(kind="directory", path=Path(directory).name))
        return load_condition(directory, pair, condition, advice, build_sha256=build_sha256,
                              source=dict(kind='directory', path=Path(directory).name))
    source = dict(kind='huggingface', repo=hf_repo, revision=hf_revision)
    if hf_subset is None:
        # Historical revisions store the verified JSON inputs at the root.
        root = download_from_hub(hf_repo, hf_revision, pair, condition, advice,
                                 snapshot_download=snapshot_download, cache_dir=cache_dir)
        if (root / 'inputs/build.json').is_file():
            return load_condition(root, pair, condition, advice, build_sha256=build_sha256, source=source)
        hf_subset = '2026-may-jul'
    _check(hf_subset in HF_SUBSETS, f'Unknown Hugging Face subset: {hf_subset}')
    _check(hf_revision and hf_revision.strip() and hf_revision not in ('main', 'master'),
           'Use a tag or commit hash for reproducible evaluation')
    if snapshot_download is None:
        from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(repo_id=hf_repo, repo_type='dataset', revision=hf_revision,
                                      allow_patterns=[f'{hf_subset}/decisions.parquet', f'{hf_subset}/rates/*.csv'],
                                      cache_dir=cache_dir))
    source['subset'] = hf_subset
    return load_published_condition(snapshot / hf_subset, pair, condition, advice, build_sha256, source)


def load_published_condition(root, pair, condition, advice, build_sha256, source):
    """Restore one condition from Parquet for the evaluator's existing byte-level verification."""
    import pyarrow.parquet as pq
    _check(pair in PAIRS and condition in CONDITIONS and advice in ADVICE, 'Unknown evaluation condition')
    path = root / 'decisions.parquet'
    folder = Path('inputs', pair, condition, advice)
    metadata = pq.read_schema(path).metadata
    rows = pq.read_table(path, filters=[('pair', '=', pair), ('condition', '=', condition),
                                        ('advice', '=', advice)]).to_pylist()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / folder).mkdir(parents=True)
        for relative in (Path('inputs/build.json'), folder / 'manifest.json'):
            (work / relative).write_bytes(metadata[relative.as_posix().encode()])
        shutil.copytree(root / 'rates', work / 'rates')
        for row in rows:
            # Restore the original JSON field order for the file hash recorded during generation.
            obs = row['observation']
            observation = {k: obs[k] for k in ('decision', 'totalDecisions', 'remainingAfterThis', 'now', 'priceSource')}
            if obs['prices'] is not None:
                observation['prices'] = [{k: day[k] for k in ('date', 'open', 'high', 'low', 'close')}
                                         for day in obs['prices']]
            stem = f"{row['decision']:02d}"
            image_name = None
            if row['image'] is not None:
                image_name = stem + '.png'
                (work / folder / image_name).write_bytes(row['image']['bytes'])
            item = dict(at=row['at'], system=row['system'], observation=observation, image=image_name)
            (work / folder / (stem + '.json')).write_text(json.dumps(item, ensure_ascii=False, indent=2) + '\n',
                                                       encoding='utf-8', newline='\n')
        data = load_condition(work, pair, condition, advice, build_sha256=build_sha256, source=source)
    data.root = root
    return data
