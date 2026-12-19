import sys
from collections import Counter
from pathlib import Path


def filepath(p):
    d = Path(p)
    if d.is_dir():
        (d,) = list((d / "generated").glob("*.slp"))
    return d


def data(p):
    return filepath(p).read_bytes()


def sizes(b):
    assert b[15] == 0x35
    return {b[i]: 1 + int.from_bytes(b[i + 1 : i + 3], "big") for i in range(17, 16 + b[16], 3)}


def records(b):
    lens = sizes(b)
    end = 15 + int.from_bytes(b[11:15], "big")
    pos = 16 + b[16]
    while pos < end:
        cmd = b[pos]
        nextpos = pos + lens[cmd]
        yield cmd, pos, nextpos
        pos = nextpos
    assert pos == end


def summary(p):
    b = data(p)
    print(p, len(b), sizes(b))
    print(Counter(i for i, _, _ in records(b)))
    print("first", [(hex(i), s) for i, s, t in list(records(b))[:15]])
    print("last", [(hex(i), s) for i, s, t in list(records(b))[-11:]])
    print(b[15 + int.from_bytes(b[11:15], "big") :][:390])


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summary(p)
