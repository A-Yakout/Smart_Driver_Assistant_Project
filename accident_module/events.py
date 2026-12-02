from __future__ import annotations

import json
from pathlib import Path

from core.accident_event import AccidentEvent


def append_events(output_path: Path, event: AccidentEvent) -> dict:
    payload = event.to_dict()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload
