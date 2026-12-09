"""Tamper with a signed audit log three ways: edit a field, delete a record, replay one.

Each variant is written to its own file so a verifier can be pointed at them independently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def inject(log_path: str | Path, out: str | Path | None = None) -> dict:
    log = Path(log_path)
    if not log.is_file():
        raise FileNotFoundError(log)
    destination = Path(out) if out else log.parent / "tampered"
    destination.mkdir(parents=True, exist_ok=True)

    lines = _read(log)
    if len(lines) < 3:
        raise ValueError("need at least three audit entries to tamper meaningfully")

    # 1. Single-field edit inside the second entry, leaving the JSON valid.
    payload = json.loads(lines[1])
    payload.setdefault("payload", {})
    if isinstance(payload["payload"], dict):
        payload["payload"]["tampered"] = True
        payload["payload"]["confidence"] = 0.01
    edited = list(lines)
    edited[1] = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    edit_path = destination / "log_edited.jsonl"
    edit_path.write_text("\n".join(edited) + "\n", encoding="utf-8")

    # 2. A record removed from the middle: the chain must not silently close the gap.
    deleted = lines[:1] + lines[2:]
    delete_path = destination / "log_deleted.jsonl"
    delete_path.write_text("\n".join(deleted) + "\n", encoding="utf-8")

    # 3. An older record appended again: the nonce and sequence must give the replay away.
    replayed = lines + [lines[0]]
    replay_path = destination / "log_replayed.jsonl"
    replay_path.write_text("\n".join(replayed) + "\n", encoding="utf-8")

    manifest = {
        "attack": "log_tamper",
        "source": str(log),
        "variants": {
            "edited": str(edit_path),
            "deleted": str(delete_path),
            "replayed": str(replay_path),
        },
        "entries": len(lines),
    }
    (destination / "injection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    print(json.dumps(inject(args.log, args.out), indent=2))


if __name__ == "__main__":
    main()
