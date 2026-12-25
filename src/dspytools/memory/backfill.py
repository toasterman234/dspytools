"""Detached embedding backfill for one memory.

Usage: python -m dspytools.memory.backfill <memory_id>

Spawned by dspytools agent run --async-memory-save after the memory node
has been stored without a vector. Exits 0 when the memory is embedded.
"""

from __future__ import annotations

import sys
import time


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m dspytools.memory.backfill <memory_id>", file=sys.stderr)
        return 2
    memory_id = args[0]
    from dspytools.memory.manager import get_memory_manager

    started = time.time()
    try:
        ok = get_memory_manager().embed_memory(memory_id)
    except Exception as err:  # noqa: BLE001 - background best-effort
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} backfill {memory_id} error {type(err).__name__}: {err}"[:400])
        return 1
    print(
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} backfill {memory_id} "
        f"{'embedded' if ok else 'not embedded'} in {time.time() - started:.2f}s"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
