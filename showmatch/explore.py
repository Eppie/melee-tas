"""Search using actual contacts as branch points and tapes as edges."""

from collections import Counter
import numpy as np


def diversity(line):
    b = line.beat
    return (
        b.kind,
        b.moves,
        tuple(np.floor((np.array(b.x) + 5) / 15).astype(int)),
        tuple(np.floor((np.array(b.y) + 3) / 14).astype(int)),
    )


def pool(candidates, width):
    """Favor different endings, ancestors and attacks, even at comparable scores."""
    selected = []
    seen = set()
    best = {}
    for score, line in candidates:
        key = diversity(line)
        if key not in best or best[key][0] < score:
            best[key] = (score, line)
    todo = list(best.values())
    parents = Counter()
    moves = Counter()
    while todo and len(selected) < width:

        def value(pair):
            score, row = pair
            return score - 2 * parents[row.parent] - 1.8 * moves[row.beat.moves]

        k = max(range(len(todo)), key=lambda i: value(todo[i]))
        score, line = todo.pop(k)
        if line in seen:
            continue
        selected.append(line)
        parents[line.parent] += 1
        moves[line.beat.moves] += 1
        seen.add(line)
    return selected
