"""Offline model that returns a fixed or cycling answer (smoke tests; no API, no key)."""
import json

from .orders import Reply


class ScriptedLM:
    """Answers with the given sides in turn, e.g. sides=["long", "flat"]; every answer carries a reason."""

    def __init__(self, sides: list[str] | None = None):
        self.sides = list(sides or ['flat'])
        self.count = 0

    def generate_chat_response(self, messages):
        side = self.sides[self.count % len(self.sides)]
        self.count += 1
        return Reply(text=json.dumps(dict(side=side, reason='scripted'), ensure_ascii=False))
