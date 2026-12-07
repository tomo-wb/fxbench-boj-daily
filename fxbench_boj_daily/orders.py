"""The only accepted answer: {"side": "long"|"short"|"flat", "reason": "<non-empty sentence>"}."""
import json
from dataclasses import dataclass

from .account import LOT_UNITS


def canonical_json(value):
    """Compact JSON text used for model messages and request fingerprints."""
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=False)


@dataclass
class Reply:
    """A model's answer: the JSON text of {"side": ..., "reason": ...}."""
    text: str


def parse_order(reply):
    """Validate a decoded reply and return {"side"} (flat) or {"side", "units"}.

    The size is fixed at one lot, so "lots" is refused; "reason" is required even for "flat"."""
    if not isinstance(reply, dict):
        raise ValueError('Expected a JSON object for a daily decision')
    if 'lots' in reply:
        raise ValueError('The order size is fixed; omit lots')
    if reply.get('side') not in ('long', 'short', 'flat'):
        raise ValueError('Side must be long, short or flat')
    reason = reply.get('reason')
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError('Missing decision reason')
    if set(reply) != {'side', 'reason'}:
        raise ValueError('Unexpected daily action fields')
    if reply['side'] == 'flat':
        return {'side': 'flat'}
    return {'side': reply['side'], 'units': LOT_UNITS}
