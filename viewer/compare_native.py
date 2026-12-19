"""Check processed controller inputs, fighter states, items, markers and result."""

import hashlib
import sys
from collections import Counter

from records import data, records


def body(path):
    b = data(path)
    events = []
    for k, i, j in records(b):
        if k in (0x10, 0x36):  # Gecko data and game header
            continue
        rec = b[i:j]
        if k == 0x37:
            # Playback consumes processed input and zeroes physical button and
            # trigger fields on regeneration. verify.py checks those against
            # the input tape directly, including the two analog triggers.
            assert len(rec) == 67
            rec = rec[:49] + rec[59:]
        events.append(rec)
    return events


def compare(ref, *plays):
    a = body(ref)
    kinds = Counter(x[0] for x in a)
    print(ref, hashlib.sha256(data(ref)).hexdigest())
    for p in plays:
        b = body(p)
        assert len(a) == len(b), (len(a), len(b))
        mismatches = [
            (i, hex(x[0]), int.from_bytes(x[1:5], "big", signed=True))
            for i, (x, y) in enumerate(zip(a, b))
            if x != y
        ]
        assert not mismatches, (p, len(mismatches), mismatches[:6])
        print(
            p,
            "matched",
            kinds[0x3A],
            "frames,",
            kinds[0x37],
            "processed inputs,",
            kinds[0x38],
            "fighter updates,",
            kinds[0x3F],
            "Fountain platform updates,",
            kinds[0x41],
            "Stadium updates and result",
        )


if __name__ == "__main__":
    compare(*sys.argv[1:])
