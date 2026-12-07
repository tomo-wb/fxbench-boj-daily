"""Chat Completions model adapter with a resumable journal of every request.

Each reply must be {"side": ..., "reason": ...} ("flat" also needs a reason). An invalid reply is kept under
`invalid/` and asked once more; a second invalid reply stops the run."""
import getpass
import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from openai import OpenAI

from .orders import Reply, canonical_json, parse_order

ENDPOINTS = {
    'openai': ('https://api.openai.com/v1', 'OPENAI_API_KEY'),
    'sarashina': ('https://api.sarashina.ai/v1', 'SARASHINA_API_KEY'),
}


def digest(value):
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def save_reply(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False)
    Path(f.name).replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def user_text(message):
    """Text of a user message whose content is a string or text-and-image parts."""
    content = message['content']
    if isinstance(content, str):
        return content
    texts = [part['text'] for part in content if part.get('type') == 'text']
    if len(texts) != 1:
        raise ValueError('Expected exactly one text part in the user message')
    return texts[0]


def is_boj_daily(obs):
    """Observations of this dataset (inputs plus the account added by the evaluator)."""
    return {'decision', 'totalDecisions', 'priceSource', 'account'} <= obs.keys() and 'substitute' not in obs


def evaluation_key(key_name):
    if key_name == 'OPENAI_API_KEY':
        project_key = os.environ.get('FXBENCH_OPENAI_API_KEY', '').strip()
        if project_key and not project_key.startswith('{{secret:'):
            return project_key
    key = os.environ.get(key_name, '').strip()
    if key and not key.startswith('{{secret:'):
        return key
    if sys.stdin is None or not sys.stdin.isatty():
        raise ValueError(f'Set {key_name} in the evaluation process environment for a non-interactive run')
    with warnings.catch_warnings():  # stop before getpass falls back to visible input
        warnings.simplefilter('error', getpass.GetPassWarning)
        try:
            key = getpass.getpass(f'{key_name} (hidden, this run only): ').strip()
        except (getpass.GetPassWarning, EOFError):
            raise ValueError(f'Hidden input unavailable. Set {key_name} in the evaluation environment') from None
    if not key or key.startswith('{{secret:'):
        raise ValueError(f'No API key entered for {key_name}')
    return key


class TradingChatLM:
    def __init__(self, provider: Literal['openai', 'sarashina', 'compatible'], model: str, journal_directory: str,
                 reasoning_effort: Literal['low', 'medium', 'high'] | None = 'low',
                 max_completion_tokens: int = 4096, base_url: str | None = None, api_key_env: str | None = None):
        if max_completion_tokens < 1:
            raise ValueError('max_completion_tokens must be positive')
        if provider == 'compatible':
            if not base_url or not api_key_env:
                raise ValueError('compatible requires base_url and api_key_env')
            key_name = api_key_env
        elif provider in ENDPOINTS and base_url is None and api_key_env is None:
            base_url, key_name = ENDPOINTS[provider]
        else:
            raise ValueError('Use provider=compatible for a custom base_url and api_key_env')
        self.base_url = base_url
        key = evaluation_key(key_name)
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.directory = Path(journal_directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=120, max_retries=3)

    def generate_chat_response(self, messages):
        obs = json.loads(user_text(messages[-1]))
        if not is_boj_daily(obs):
            raise ValueError('Expected a BOJ daily observation with an account')
        params = dict(model=self.model, messages=messages)
        if self.provider != 'compatible' and self.reasoning_effort is not None:
            params['reasoning_effort'] = self.reasoning_effort
        if self.provider == 'sarashina':
            params['temperature'] = 0
        if self.provider != 'compatible':
            params.update(max_completion_tokens=self.max_completion_tokens, response_format={'type': 'json_object'})
        fingerprint = digest([self.base_url, params]) if self.provider == 'compatible' else digest(params)
        path = self.directory / f"{obs['decision']:03d}-{fingerprint}.json"
        if path.exists():
            record = read_json(path)
            if record['requestDigest'] != fingerprint:
                raise ValueError('Cached model input mismatch')
        else:
            record = self._request(params, path, fingerprint)
        return Reply(text=record['response'])

    def _request(self, params, path, fingerprint):
        for attempt in (1, 2):
            rejected = self.directory / 'invalid' / f'{path.stem}-{attempt}.json'
            if rejected.exists():
                continue
            response = self.client.chat.completions.create(**params)
            choice = response.choices[0]
            if self.provider != 'compatible' and response.model != params['model']:
                raise ValueError(f"Expected {self.model}, received {response.model}; use a pinned model ID")
            record = dict(requestDigest=fingerprint, messages=params['messages'], response=choice.message.content,
                          id=response.id, model=response.model, finish=choice.finish_reason,
                          usage=response.usage.model_dump() if response.usage else None)
            try:
                if choice.finish_reason != 'stop':
                    raise ValueError(f'Incomplete answer: {choice.finish_reason}')
                parse_order(json.loads(record['response']))
            except (ValueError, TypeError) as error:
                save_reply(rejected, dict(record, error=str(error)))
                continue
            save_reply(path, record)
            return record
        raise ValueError(f'Two invalid replies for {path.stem}; see the invalid journal')
