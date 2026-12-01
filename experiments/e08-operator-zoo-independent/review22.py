"""Paid same-9B thinking observations, only D-cal and D-select."""
import asyncio
import json
from pathlib import Path

import lab


if __name__=='__main__':
    if not lab.ISOLATED:
        lab.sandbox([],script='review22.py')
    else:
        total = 0
        for p in Path('/work').rglob('*.attempts.jsonl'):
            total += sum(1 for _ in p.open())
        previous = Path('/work/review22.attempts.jsonl')
        spent = sum(1 for _ in previous.open()) if previous.exists() else 0
        # Conservatively count even shared baseline and failed format work against 22's dev cap.
        remaining = lab.CFG['budgets']['dev_calls_per_operator'] - total
        if remaining<=0:
            raise RuntimeError('operator22 development budget exhausted')
        asyncio.run(lab.baseline_inner(['cal','select'],thinking=True,suffix='review22',max_calls=remaining+spent))
