"""Evaluation only. Rebuild ten exchanges and a failed alternative per root.
All times and labels in this file are withheld from the search process.
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np

from arena import Engine, Match, HERE, portable
import decisions
from duels import Budget
from opportunity_bench import SHELL, digest
from showmatch import save_json


GAMES = {
    "ShellGame": SHELL,
    "FaultLine": Match(1, "POKEMON_STADIUM", (1, 18), (1, 0)),
    "buffered": Match(20261224),
}


@dataclass(frozen=True)
class Case:
    name: str
    archive: str
    choice: int
    end: int
    condition: str
    negative: bool = False


CASES = [
    Case("slide", "ShellGame", 2308, 2352, "Backward slide evades a kick and punishes its recovery"),
    Case("double", "ShellGame", 2620, 2735, "Two wall techs, two trades and a simultaneous stock loss"),
    Case("string", "ShellGame", 3097, 3181, "Four one-frame aerial landings followed by another hit"),
    Case(
        "survive",
        "ShellGame",
        3565,
        3698,
        "Escape a committed anti-air at low altitude, take ledge and hit back",
    ),
    Case(
        "reflect",
        "ShellGame",
        5316,
        5358,
        "Four changes of owner of one egg before it interrupts a grab",
    ),
    Case("dodge", "ShellGame", 5945, 6020, "Get past a grab and punish"),
    Case("seam", "FaultLine", 4908, 5016, "Fall through the stage, return fire and survive"),
    Case(
        "pressure",
        "buffered",
        28,
        250,
        "Break shield and hit the first vulnerable frame after the launch",
    ),
    Case("runoff", "buffered", 389, 441, "Avoid walking into a long telegraphed attack", True),
    Case("reach", "buffered", 906, 945, "Chase a launch and tip without requiring inward SDI", True),
]


def take(tape, first, last):
    return tape[first + 122 : last + 123]


def changes(case, tape):
    r = tape.copy()

    def edit(f, j, **values):
        for k, v in values.items():
            r[k][f + 122, j] = v

    if case.name == "slide":
        take(r, 2308, 2326).main_x[:, 1] = 24
    elif case.name == "survive":
        edit(3565, 0, main_x=-50)
    elif case.name == "dodge":
        edit(5945, 0, main_x=79)
    elif case.name == "seam":
        edit(4911, 0, main_y=-60)
    elif case.name == "pressure":
        edit(28, 1, main_x=-79)
    elif case.name == "runoff":
        edit(435, 1, c_y=int(r.c_y[414 + 122, 1]))
        edit(414, 1, c_y=0)
    elif case.name == "reach":
        edits = json.loads((HERE / "runs/buffered/HighWater.chase.json").read_text())["edits"]
        for j, name in enumerate(["Falcon", "Marth"]):
            for change in edits[name]:
                for f in range(change["first"], min(945, change["through"]) + 1):
                    edit(f, j, **change["set"])
    else:
        return
    yield r


def test(name, trace, flight):
    a = trace.p.action_id
    hits = trace.h.kind
    x, y = trace.p.pos_x, trace.p.pos_y
    if name == "slide":
        return trace.h.action[-1, 0] == 69 and not hits[-27:, 1].any()
    if name == "double":
        wall = np.isin(a, [202, 203, 204]).any(0)
        return (
            wall.all()
            and (hits > 0).all(1).sum() >= 2
            and (np.diff(trace.p.stocks.astype(int), axis=0) < 0).all(1).any()
        )
    if name == "string":
        slips = (a[1:-1, 0] >= 70) & (a[1:-1, 0] <= 74) & (a[:-2, 0] != a[1:-1, 0]) & (a[2:, 0] == 29)
        return slips.sum() >= 4 and hits[-1, 1] == 1
    if name == "survive":
        return (a[:, 1] == 56).any() and (a[:, 0] == 252).any() and hits[-1, 1] == 1
    if name == "reflect":
        active = flight.exists.astype(bool)
        owners = flight.owner[active]
        return (
            len(np.unique(flight.spawn_id[active])) == 1
            and (np.diff(owners) != 0).sum() >= 4
            and hits[-1, 1] == 2
            and a[-2, 1] == 212
        )
    if name == "dodge":
        return (a[:, 0] == 212).any() and not (a[:, 0] == 213).any() and hits[-1, 0] == 1
    if name == "seam":
        return (
            y[:, 0].min() < -80
            and hits[-1, 1]
            and y[-1, 0] > -10
            and (trace.p.stocks[0] == trace.p.stocks[-1]).all()
        )
    if name == "pressure":
        return (
            (a[:, 0] == 205).any()
            and hits[-1, 0]
            and trace.p.hurtbox_state[-2, 0] != 0
            and trace.p.hurtbox_state[-1, 0] == 0
        )
    if name == "runoff":
        return hits[-5:, 0].any() and not hits[-5:, 1].any()
    if name == "reach":
        # Reject the stationary tipper when it needs the opponent's help.
        return (
            trace.h.action[-1, 0] == 60
            and abs(x[-1, 1] - x[-26, 1]) > 5
            and trace.p.percent[-1, 0] - trace.p.percent[-2, 0] >= 19.9
        )
    raise KeyError(name)


def near(case, rows, e):
    """Find a local boundary by perturbation. Prefer a single raw unit."""
    shift = case.choice - int(e.now.frame) - 1
    for magnitude in (1, -1, 4, -4, 0):
        variations = []
        for j in [0, 1]:
            for k in range(shift, len(rows)):
                if magnitude:
                    for field in ("main_x", "main_y"):
                        if not rows[field][k, j]:
                            continue
                        data = rows.copy()
                        data[field][k, j] += magnitude
                        portable(data[k : k + 1])
                        if not np.array_equal(data[k], rows[k]):
                            variations.append(data)
                elif rows.buttons[k, j] or rows.c_x[k, j] or rows.c_y[k, j]:
                    data = rows.copy()
                    for field in ("buttons", "l", "r", "c_x", "c_y"):
                        data[field][k, j] = 0
                    variations.append(data)
        if not variations:
            continue
        obs, _, flight = e.run(np.stack(variations), follow=(86, -1))
        for data, t, f in zip(variations, obs, flight, strict=True):
            if bool(test(case.name, t, f)) == case.negative:
                return data
    raise ValueError(f"No nearby alternative for {case.name}")


def record(case, e, tape):
    first = max(-122, case.choice - 60)
    prefix = tape[: first + 122]
    rows = take(tape, first, case.end)
    e.restart(prefix)
    trial = next(changes(case, tape), None)
    foil = take(trial, first, case.end) if trial is not None else near(case, rows, e)
    t, m, f = e.run(np.stack((rows, foil)), follow=(86, -1))
    success = [bool(test(case.name, u, v)) for u, v in zip(t, f)]
    if success != [not case.negative, case.negative]:
        raise ValueError(f"{case.name} reference and foil labels {success}")
    edits = []
    for k, j in zip(*np.where(rows != foil)):
        edits.append(
            dict(
                frame=int(k) + first,
                port=int(j),
                fields={
                    name: int(foil[name][k, j])
                    for name in rows.dtype.names
                    if rows[name][k, j] != foil[name][k, j]
                },
            )
        )
    if not edits:
        raise ValueError("Identical counterfactual")
    report = dict(
        **asdict(case),
        match=asdict(e.match),
        first_editable=first,
        prefix=digest(prefix),
        original=digest(rows),
        foil=digest(foil),
        success=success,
        changes=edits,
    )
    for label, i in [("reference", 0), ("alternative", 1)]:
        report[label] = dict(
            frames=int(m[i]),
            last=t.p.action_id[i, -1].tolist(),
            contacts=t.frame[i][t.h.kind[i].any(1)].tolist(),
            stocks=t.p.stocks[i, -1].tolist(),
        )
    if case.name == "slide":
        proof = decisions.probe_coast(e, rows, t[0], Budget(e, 10000))
        assert proof and proof["neighbors_lost"] == [(22, 2331), (24, 2332)]
        report["proof"] = proof
    if case.name == "reflect":
        active = f.exists[0].astype(bool)
        owner = f.owner[0, active]
        report.update(
            spawn=int(f.spawn_id[0, active][0]),
            flips=t.frame[0, active][1:][np.diff(owner) != 0].tolist(),
        )
        assert report["flips"] == [5316, 5338, 5342, 5354]
    return report


def build(destination):
    records = []
    for archive, match in GAMES.items():
        with Engine(match, 8) as e:
            tape = np.load(HERE / "runs" / archive / "inputs.npy").view(np.recarray)
            for case in CASES:
                if case.archive != archive:
                    continue
                result = record(case, e, tape)
                print(case.name, result["success"], len(result["changes"]), "changes")
                records.append(result)
    save_json(destination, records)
    return records


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "measurements/reference-cases.json")
    build(parser.parse_args().out)
