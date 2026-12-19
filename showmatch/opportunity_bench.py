"""Offline reference experiments. Future pads are loaded only by this evaluator."""
from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import audit
from arena import Engine, Match, HERE
from duels import Budget, slide_options, exhibit, join
import publish
from showmatch import destination, save_json


SHELL = Match(1197, "POKEMON_STADIUM", (14, 25), (0, 3))


def digest(tape):
    return hashlib.sha256(tape.tobytes()).hexdigest()


def validate(e, root, pads, option):
    e.rollback(root)
    trace = e.advance(pads)
    facts = option.info
    j = facts["evader"]
    k = int(facts["hit"] - root.last.frame[0] - 1)
    assert trace.h.action[k,1-j] == facts["reply"]
    start, end = facts["lead"], facts["lead"]+facts["held"]
    for value, when in facts["neighbors_lost"]:
        changed = pads.copy()
        changed.main_x[start:end,j] = value
        e.rollback(root)
        t = e.advance(changed)
        i = int(when - root.last.frame[0] - 1)
        assert t.h.action[i,j] == facts["threat"] and not t.h.kind[i,1-j]
    e.rollback(root)
    return trace


def paired_preview(out, seed, cap, threads, playback):
    reference = np.load(HERE/"runs/ShellGame/inputs.npy", mmap_mode="r")
    prefix = reference[:2248+122].copy().view(np.recarray)
    del reference
    rng = np.random.default_rng(seed)
    with Engine(SHELL,threads) as e:
        e.advance(prefix)
        root = e.checkpoint()
        budget = Budget(e,cap)
        options = slide_options(e,rng,budget)
        search = budget.report()
        if not options:
            save_json(out/"search.json",search)
            raise ValueError("No conversion within budget")
        best = options[0]
        extension = exhibit(e,rng,best)
        receipt = dict(match=asdict(SHELL), prefix_sha256=digest(prefix), editable=2248,
                       search_seed=seed, search=search, selected=best.info,
                       shared_tail=len(extension), alternatives=[o.info for o in options[1:9]])
        trace = validate(e, root, join(best.pads,extension), best)
        print(search["frames"], "candidate frames", search["seconds"], "seconds", best.info)
        print("Shared tail", len(extension))
        for key, pads in (("counter", best.pads), ("neighbor", best.foil)):
            rows = join(prefix,pads,extension)
            out_file = out/f"{key}.slp"
            np.save(out/f"{key}.npy", rows)
            if playback == "raw":
                publish.write(SHELL,rows,out_file,no_contest=True)
            else:
                publish.native(SHELL,rows,out_file,verify=playback=="verify",no_contest=True)
            game = publish.check_inputs(SHELL,rows,out_file)
            t = e.restart(rows)
            for j, port in enumerate(game.frames.ports):
                post = port.leader.post
                for name, ref in (("pos_x",post.position.x), ("pos_y",post.position.y),
                                  ("action_id",post.state), ("percent",post.percent)):
                    np.testing.assert_array_equal(t.p[name][:,j],np.asarray(ref)[1:])
            if key == "counter":
                assert trace.tobytes() == t[len(prefix):].tobytes()
            receipt[key] = dict(inputs=digest(rows), slp=audit.digest(out_file), playback=playback,
                                checks=audit.report(out_file))
            print(out_file)
            save_json(out/"receipt.json",receipt)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--cap", type=int, default=10_000_000)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--playback", choices=["raw","native","verify"], default="verify")
    p.add_argument("--out", type=Path, default=HERE/"runs"/"LipRead")
    args = p.parse_args()
    target = destination(args.out)
    print(target)
    paired_preview(target,args.seed,args.cap,args.threads,args.playback)
