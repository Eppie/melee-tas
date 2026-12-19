"""Vary plans by seed. Compare resulting fights independently of stick noise.

A signature keeps the ordered contacts and stock losses, ignoring elapsed
frames, individual hitbox IDs and position. No inputs are read from previous
games. The optional comparison record only contains observed outcomes.
"""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import warnings
from pathlib import Path
import numpy as np


def move(pair):
    return int(pair[0]) * 1024 + int(pair[1])


# Nana uses her own ground and air action IDs for the two-Climber spin.
# Keep the actual contacts in the tape and event log. For variety, the
# pair are executing one Squall Hammer, whichever hammer connects first.
SQUALL = {359: 344, 360: 346}


def partner_token(token, chars):
    if token <= 0:
        return token
    a, b = divmod(token, 1024)
    if chars[0] == 10:
        a = SQUALL.get(a, a)
    if chars[1] == 10:
        b = SQUALL.get(b, b)
    return a * 1024 + b


def partner_moves(moves, chars):
    """The contact worker indexes actions by the victim, in reverse port order."""
    if 10 not in chars:
        return moves
    result = moves.copy()
    for j in (0, 1):
        if chars[1 - j] == 10:
            for aid, leader in SQUALL.items():
                result[moves[:, j] == aid, j] = leader
    return result


def contacts(beats, *, partners=True):
    result = []
    last = None
    for b in beats:
        if b.kind not in ("hit", "trade", "grab", "parry", "clash"):
            continue
        token = move(b.moves)
        if partners and (b.moves[0] in SQUALL or b.moves[1] in SQUALL):
            token = partner_token(token, b.characters)
        if not token:
            token = -1 if b.kind == "parry" else -2 if b.kind == "clash" else -3
        # One multi-hit attack counts as one, irrespective of tick count.
        if last != token or b.duration >= 12:
            result.append(token)
        last = token
    return result


def matches(path):
    path = Path(path)
    if path.is_file():
        yield path
    elif (path / "variety.json").is_file():
        yield path / "variety.json"
    elif path.is_dir():
        yield from sorted(path.glob("*/variety.json"))
    else:
        raise FileNotFoundError(path)


SCHEMA = "tas-contacts-2"


def load(paths, *, rebuilding=False):
    seen = set()
    for path in paths:
        for f in matches(path):
            if f.resolve() in seen:
                continue
            seen.add(f.resolve())
            with f.open() as stream:
                record = json.load(stream)
            if record.get("schema") == "tas-contacts-1":
                if not rebuilding:
                    warnings.warn(
                        "Older variety records may omit the first exchange. "
                        "Run variety.py --rebuild to count from the start.",
                        stacklevel=2,
                    )
                record["partial"] = True
            elif record.get("schema") != SCHEMA:
                raise ValueError(f"Expected a showmatch variety.json at {f}")
            yield rebuild(record, f.parent) if rebuilding else record


def signature(seq):
    return hashlib.sha256(np.asarray(seq, "<i4").tobytes()).hexdigest()


def identify(record):
    # A regenerated copy should not crowd a different fight out of the
    # recent list. The same sequence on independent seeds still counts.
    return record["seed"], tuple(record["contacts"]), tuple(record["losses"])


def unique(records):
    seen = set()
    for rec in records:
        key = identify(rec)
        if key not in seen:
            seen.add(key)
            yield rec


def recent(folder, match, limit, *other_archives):
    """Only consult finished games in the caller's own archive."""
    if limit <= 0:
        return []
    paths = {}
    for root in dict.fromkeys(Path(p).resolve() for p in (folder, *other_archives)):
        for f in root.glob("*/variety.json"):
            try:
                if (f.parent / "receipt.json").is_file():
                    paths[f] = f.stat().st_mtime_ns
            except OSError:
                continue
    chosen = []
    seen = set()
    for f in sorted(paths, key=lambda p: (paths[p], str(p)), reverse=True):
        try:
            record = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (
            isinstance(record, dict)
            and record.get("schema") == SCHEMA
            and record.get("chars") == list(match.chars)
            and record.get("stage") == match.stage
            and isinstance(record.get("seed"), int)
            and record["seed"] != match.seed
            and all(
                isinstance(record.get(key), list) and all(isinstance(n, int) for n in record[key])
                for key in ("finishes", "losses", "contacts")
            )
            and record.get("transformations", match.stadium_transformations)
            == match.stadium_transformations
        ):
            key = identify(record)
            if key in seen:
                continue
            seen.add(key)
            chosen.append(f)
            if len(chosen) >= limit:
                break
    return chosen


def rebuild(record, folder):
    """Explicit audit only. The generator never opens another game's inputs."""
    from arena import Engine, Match
    from paths import history
    import phantoms

    match = Match(**json.loads((folder / "config.json").read_text())["match"])
    with Engine(match, 1) as e:
        tape = np.load(folder / "inputs.npy", allow_pickle=False)
        before = e.last.copy()
        trace = e.advance(tape)
        beats = phantoms.attribute(history(before, trace), phantoms.observe(e, tape, trace))
        result = Variation(match)
        result.chapters = record["themes"]
        return dict(
            result.record(beats), prior=record["prior"], techniques=record.get("techniques", [])
        )


def ngrams(tokens, n):
    return list(zip(*(tokens[i:] for i in range(n))))


def overlap(a, b):
    if not a and not b:
        return 0.0
    return sum((Counter(a) & Counter(b)).values()) / max(1, min(len(a), len(b)))


def longest(left, right):
    """Longest uninterrupted common subsequence, with no time warping."""
    hit = {}
    best = 0
    lookup = {}
    for i, x in enumerate(right):
        lookup.setdefault(x, []).append(i)
    for x in left:
        hit = {k: hit.get(k - 1, 0) + 1 for k in lookup.get(x, ())}
        if hit:
            best = max(best, max(hit.values()))
    return best


def compare(a, b):
    l, r = a["contacts"], b["contacts"]
    return dict(
        seeds=[a["seed"], b["seed"]],
        identical=l == r,
        opening_shared=sum(1 for _ in itertools.takewhile(lambda t: t[0] == t[1], zip(l, r))),
        longest_run=longest(l, r),
        pairs=round(overlap(ngrams(l, 2), ngrams(r, 2)), 4),
        triples=round(overlap(ngrams(l, 3), ngrams(r, 3)), 4),
        same_finish=a["finishes"][-1:] == b["finishes"][-1:],
        same_stock_order=a["losses"] == b["losses"],
    )


def summarize(records):
    pairs = [
        compare(a, b)
        for a, b in itertools.combinations(records, 2)
        if a["chars"] == b["chars"]
        and a["stage"] == b["stage"]
        and a.get("transformations") == b.get("transformations")
    ]
    stats = dict(
        games=len(records),
        pairs=len(pairs),
        incomplete_openings=sum(bool(r.get("partial")) for r in records),
        openings=len({tuple(r["contacts"][:4]) for r in records}),
        finish_sequences=len({tuple(r["finishes"]) for r in records}),
        stock_orders=len({tuple(r["losses"]) for r in records}),
    )
    if pairs:
        stats["equal"] = {
            k: sum(p[k] for p in pairs) for k in ("identical", "same_finish", "same_stock_order")
        }
        stats["similarity"] = {
            k: dict(mean=round(float(np.mean([p[k] for p in pairs])), 4), max=max(p[k] for p in pairs))
            for k in ("opening_shared", "longest_run", "pairs", "triples")
        }
        stats["closest"] = max(pairs, key=lambda q: (q["triples"], q["longest_run"]))
    return stats


class Variation:
    def __init__(self, match, avoid=()):
        self.match = match
        # Independent of the timing of worker completion or playback.
        r = np.random.default_rng([match.seed, 0x5A6D])
        self.sync = int(r.choice([0, 0, 0, 2, 2, 3, 4]))
        self.margin = 2 if r.random() < 0.31 else 1
        self.open = r.choice(
            ["free", "contest", "rush", "answer", "collision", "cross"],
            p=[0.08, 0.22, 0.20, 0.17, 0.16, 0.17],
        ).item()
        self.stance = r.uniform(0.75, 1.3, 4)
        self.bias = r.uniform(0.85, 1.18, 7)
        self.prior = [
            rec
            for rec in unique(load(avoid))
            if tuple(rec["chars"]) == match.chars
            and rec["stage"] == match.stage
            and rec["seed"] != match.seed
            and rec.get("transformations", match.stadium_transformations)
            == match.stadium_transformations
        ]
        self.pasts = Counter()
        self.openings = Counter()
        self.finishes = Counter()
        self.next_moves = {}
        self.edited_moves = {}
        self.recent_techniques = Counter()
        self.triple_clash = 0
        for rec in self.prior:
            seq, ends = rec["contacts"], rec["finishes"]
            if 10 in match.chars:
                # Legacy summaries omit frame deltas. Map the move IDs but
                # don't guess which hits to merge without a timed trace.
                seq = [partner_token(t, match.chars) for t in seq]
                ends = [partner_token(t, match.chars) for t in ends]
            if not rec.get("partial"):
                self.openings.update(tuple(seq[:n]) for n in range(1, min(6, len(seq)) + 1))
            self.finishes.update(ends)
            self.pasts.update(set(ngrams(seq, 3)))
            self.triple_clash += int((-2, -2, -2) in ngrams(seq, 3))
            self.recent_techniques.update(set(rec.get("techniques", [])))
            for size in (3, 4, 5):
                for group in set(ngrams(seq, size)):
                    self.next_moves.setdefault(group[:-1], Counter())[group[-1]] += 1
            for group in set(ngrams(seq, 6)):
                history, follow = group[:-1], group[-1]
                for i in range(1, 5):
                    shorter = history[:i] + history[i + 1 :]
                    changed = history[:i] + (None,) + history[i + 1 :]
                    self.edited_moves.setdefault(shorter, set()).add(follow)
                    self.edited_moves.setdefault(changed, set()).add(follow)
        self.losses = []
        self.ends = []
        self.kills = Counter()
        self.sequence = []
        self.chapters = []
        # The simultaneous respawn has many possible approaches. Save
        # the three-clash lead-in for a game where it will be a surprise.
        # Treat a protracted series of clashes as one possible approach
        # alongside crossing up, aerial, ledge and open-floor contests.
        past_contest = any(
            a == b == -2 and c > 0 and any(65 <= m <= 69 for m in divmod(c, 1024))
            for a, b, c in self.pasts
        )
        self.contest_platform = not (self.triple_clash or past_contest) and r.random() < 0.20
        self.return_style = str(r.choice(["cross", "edge", "air", "duel"], p=[0.28, 0.25, 0.26, 0.21]))

    def freshness(self, solver):
        # Suppress dependence on a single specialty without excluding
        # a natural occurrence or a needed response to danger.
        return 1.0 / (1.0 + 0.65 * self.recent_techniques[solver])

    def familiar_next(self, recent):
        """Four contacts in order plus at most one edit before the next hit.

        Deletions are indexed on one side only. Dropping a different move
        from both sequences would make a two-edit match look identical.
        """
        if len(recent) < 4 or not self.next_moves:
            return set()
        suffix = tuple(recent[-5:])
        known = set(self.edited_moves.get(suffix[-4:], ()))
        if len(suffix) == 5:
            for i in range(1, 5):
                short = suffix[:i] + suffix[i + 1 :]
                changed = suffix[:i] + (None,) + suffix[i + 1 :]
                known.update(self.next_moves.get(short, ()))
                known.update(self.edited_moves.get(changed, ()))
        # An exact continuation already had a chance to lose priority.
        known.difference_update(self.next_moves.get(suffix[-4:], ()))
        return known

    def discourage_repeat(self, node, z, val):
        # Look at observable attacks only. Avoid a third familiar contact
        # only when a good alternative exists. Near-identical long runs
        # create a stronger preference for a different reply.
        # Change how the *next* stock is won. A familiar weak hit
        # in the middle of a combo or a trade can still be useful.
        if not self.next_moves and not self.kills:
            return
        moves = partner_moves(z.move, self.match.chars)
        for (j, move_id), count in self.kills.items():
            k = 1 - j
            if node.beat.percent[k] < 59:
                continue
            strong = (moves[:, k] == move_id) & (z.dmg[:, k] >= 9)
            recent = bool(self.ends and self.ends[-1] > 0 and divmod(self.ends[-1], 1024)[j] == move_id)
            val -= strong * (1.0 + 2.1 * max(0, count - 1) + 0.8 * recent)
        if not self.next_moves:
            return
        recent = contacts(node.history[-10:])
        actions = None
        for n in range(2, min(4, len(recent)) + 1):
            known = self.next_moves.get(tuple(recent[-n:]))
            if not known:
                continue
            if actions is None:
                actions = moves[:, 1] * 1024 + moves[:, 0]
            for token, freq in known.items():
                if token > 0:
                    val -= (actions == token) * ((n - 1) * 0.77 + 0.28 * min(4, freq))

        for token in sorted(self.familiar_next(recent)):
            if token > 0:
                if actions is None:
                    actions = moves[:, 1] * 1024 + moves[:, 0]
                val -= (actions == token) * 2.6

    def adjust(self, scene, rng, variant):
        from geometry import layout

        stocks = list(map(int, scene.start.end.p["stocks"]))
        tied = stocks[0] == stocks[1]
        if scene.finale:
            return scene
        # Encourage a spread of match shapes. Even a game that looks ripe
        # for a simultaneous exit may instead settle on an ordinary KO.
        if tied and stocks[0] == self.sync and min(stocks) > 1:
            scene.theme = "sync"
        else:
            themes = ["rush", "counter", "pivot", "platform", "tunnel"]
            recent = self.chapters[-2:]
            weights = np.array([1.2, 1.2, 1.2, 1.0, 0.85])
            weights[:4] *= self.stance
            weights *= [0.21 if theme in recent else 1 for theme in themes]
            if not layout(scene.start.end).platform_ends:
                weights[3] = 0.0
            if scene.index == 0 and self.open == "rush" and variant == 0:
                weights[0:2] *= 2.0
            if not scene.index or scene.theme == "sync" or rng.random() < 0.58:
                scene.theme = str(rng.choice(themes, p=weights / weights.sum()))
            if scene.theme == "platform" and not layout(scene.start.end).platform_ends:
                scene.theme = "pivot"
        if tied and max(scene.start.beat.percent) < 20 and rng.random() < 0.50:
            scene.victim = 1 - scene.victim
        if abs(stocks[0] - stocks[1]) == 1 and min(stocks) >= 2 and rng.random() < 0.22:
            scene.victim = 1 - scene.victim
        if min(stocks) == 1 and max(stocks) == 2 and self.margin == 2 and rng.random() < 0.43:
            scene.victim = int(np.argmin(stocks))
        if scene.theme == "sync":
            scene.target = int(rng.integers(95, 132))
        else:
            scene.target = int(
                np.clip(scene.target * self.bias[scene.index % len(self.bias)], 102, 165)
            )
        return scene

    def opener_cost(self, seq):
        # A common initial move is affordable. The same precise combination
        # several contacts deep should lose against a close alternative.
        return sum(
            0.8 * n * (1.0 + 0.25 * np.log2(self.openings[tuple(seq[:n])]))
            for n in range(1, min(6, len(seq)) + 1)
            if self.openings[tuple(seq[:n])]
        )

    def penalty(self, beats):
        if not self.prior and not self.kills:
            return 0.0
        seq = contacts(beats)
        if len(seq) <= len(self.sequence):
            return 0.0
        current = seq[max(0, len(self.sequence) - 2) :]
        scale = max(1.0, np.log2(1 + len(self.prior)))
        repeat = sum(min(2.0, self.pasts[key] / scale) for key in ngrams(current, 3))
        opening = self.opener_cost(seq) if not self.sequence else 0.0
        cost = min(25.0, 2.1 * repeat) + opening + min(5.0, 0.8 * self.finishes[seq[-1]])
        if self.next_moves:
            # Evaluate whole extensions too. A solver can provide several
            # contacts in one call and skip the beam's per-hit adjustment.
            altered = sum(
                seq[i] in self.familiar_next(seq[max(0, i - 5) : i])
                for i in range(max(4, len(self.sequence)), len(seq))
            )
            cost += min(12.0, 3.0 * altered)
        if seq[-1] > 0:
            for j, move_id in enumerate(divmod(seq[-1], 1024)):
                if move_id and beats[-1].losses[1 - j]:
                    cost += 14.0 * max(0, self.kills[j, move_id] - 1)
        return cost

    def accept(self, scene, end):
        seq = contacts(end.history)
        self.sequence = seq
        self.ends.append(seq[-1] if seq else 0)
        self.chapters.append(scene.theme)
        stocks = end.end.p["stocks"]
        lost = scene.start.end.p["stocks"] > stocks
        self.losses.append(int(lost[0]) + 2 * int(lost[1]))
        if self.ends[-1] > 0:
            for j, move_id in enumerate(divmod(self.ends[-1], 1024)):
                if move_id and lost[1 - j]:
                    self.kills[j, move_id] += 1

    def record(self, history=None, exchanges=()):
        if history is None:
            seq, losses, ends = self.sequence, self.losses, self.ends
        else:
            seq = contacts(history)
            losses, ends = [], []
            start = 0
            for i, b in enumerate(history):
                if any(b.losses):
                    stock = contacts(history[start : i + 1])
                    ends.append(stock[-1] if stock else 0)
                    losses.append(int(b.losses[0]) + 2 * int(b.losses[1]))
                    start = i + 1
        return dict(
            schema=SCHEMA,
            seed=int(self.match.seed),
            chars=list(self.match.chars),
            transformations=self.match.stadium_transformations,
            techniques=[r["solver"] for r in exchanges],
            stage=self.match.stage,
            prior=len(self.prior),
            themes=self.chapters,
            finishes=ends,
            losses=losses,
            contacts=seq,
            signature=signature(seq),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--rebuild", action="store_true", help="re-evaluate saved inputs from reset")
    p.add_argument(
        "--output", type=Path, help="write a separate folder with per-game records and totals"
    )
    args = p.parse_args()
    records = list(load(args.runs, rebuilding=args.rebuild))
    stats = summarize(records)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for i, record in enumerate(records):
            folder = args.output / f"{i:03}-{record['seed']}"
            folder.mkdir()
            (folder / "variety.json").write_text(json.dumps(record, indent=2) + "\n")
        (args.output / "diversity.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))
