"""Build an automatic exhibition match from a seed, with no external policy service."""

from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import secrets
import time
import numpy as np
from arena import Engine, Match, HERE, blank, portable
from matches import Director, Budget
import audit
import publish
import precision
import events
import roster
from learning import Guide
from taste import Taste

PRESETS = {
    "fast": Budget(6, 640, 1024, 1, 0, 1),
    "broadcast": Budget(8, 832, 1536, 2, 0, 1),
    "standard": Budget(10, 1280, 4096, 2, 1, 1),
    "studio": Budget(18, 2560, 8192, 5, 3, 2),
}


def destination(base):
    base = Path(base).expanduser().resolve()
    for k in range(1, 10000):
        folder = base if k == 1 else base.parent / f"{base.name}-{k}"
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise FileExistsError(base)


def seed_number(arg):
    n = int(arg, 0)
    if not 0 <= n < 2**32:
        raise argparse.ArgumentTypeError("Seed should be a 32-bit unsigned integer")
    return n


def positive(arg):
    n = int(arg)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


stage_name = roster.stage


def parse(argv=None):
    stages = ", ".join(f"{int(s)} {name}" for s, name in roster.STAGE_NAMES.items())
    p = argparse.ArgumentParser(
        description=__doc__, epilog="Versus stages by Slippi ID — " + stages
    )
    p.add_argument("--seed", type=seed_number, help="32-bit game and search seed, random if omitted")
    p.add_argument(
        "--budget",
        choices=PRESETS,
        help="standard offline, broadcast live (fast for basic or Falcon-Marth)",
    )
    p.add_argument(
        "--matchup",
        type=roster.pairing,
        metavar="P1-P2",
        help="Two fighters in port order, e.g. fox-marth or random. Default falcon-marth",
    )
    p.add_argument("--p1", metavar="FIGHTER", help="first fighter, e.g. 'Ice Climbers'")
    p.add_argument("--p2", metavar="FIGHTER", help="second fighter, e.g. Ganondorf")
    p.add_argument(
        "--planner",
        choices=("basic", "exchange", "director"),
        default="director",
        help="director with longer plans and editing (default), original exchange search, or basic contacts",
    )
    p.add_argument(
        "--stage",
        type=stage_name,
        metavar="STAGE",
        help="Stage name or Slippi ID. Use random for the six tournament stages "
             "or random-all for all 29 Versus stages.",
    )
    p.add_argument(
        "--frozen-stadium", action="store_true", help="keep the base layout on --stage stadium"
    )
    p.add_argument("--out", type=Path, help="new directory for the game and archive")
    p.add_argument(
        "--avoid",
        type=Path,
        action="append",
        default=[],
        help="prefer different exchanges from these prior game folders or a runs directory",
    )
    p.add_argument(
        "--recent",
        type=int,
        metavar="N",
        help="avoid N recent games with the same ports and stage in runs/ or next to the output (12 for unseeded games, 0 with --seed)",
    )
    p.add_argument("--variants", type=positive, help="independent drafts per stock")
    p.add_argument("--edits", type=int, help="maximum revision passes per stock")
    p.add_argument(
        "--retry-plans", type=int, metavar="N",
        help="complete up to N pruned continuations per stock (offline standard 1, studio 2)",
    )
    p.add_argument(
        "--game-edits", type=int, metavar="N",
        help="after finishing, review and regenerate up to N suffixes (offline studio 2, otherwise 0)",
    )
    p.add_argument("--width", type=positive, help="paths kept at each contact")
    p.add_argument("--batch", type=positive, help="controller pairs tried per branch")
    opening = p.add_mutually_exclusive_group()
    opening.add_argument(
        "--opening",
        choices=["auto", "pressure", "aerial", "open"],
        default="auto",
        help="vary the opening by seed, seek a shield break, hit immediately, or begin in open play",
    )
    opening.add_argument("--no-shield", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--threads", type=positive, default=16)
    p.add_argument(
        "--live",
        action="store_true",
        help="stream finalized controller inputs to an independent 60 Hz simulator",
    )
    p.add_argument(
        "--buffer",
        type=float,
        default=None,
        help="queued seconds before playback (default 8)",
    )
    p.add_argument(
        "--viewer", action="store_true", help="show the live match in a local SDL window using Dolphin"
    )
    p.add_argument(
        "--follow",
        action="store_true",
        help="open the viewer and adjust the game camera for deep chases and contacts near the frame edge",
    )
    p.add_argument(
        "--lookahead", type=positive, default=180, help="editable frames behind the live queue"
    )
    p.add_argument(
        "--playback",
        choices=["native", "verify", "raw"],
        help="use Dolphin (default with --viewer or TAS_DOLPHIN and TAS_ISO), "
             "verify both resync modes, or export from the simulator alone (default otherwise)",
    )
    p.add_argument(
        "--taste",
        type=Path,
        help="optional preferences trained from explicit comparisons by taste.py",
    )
    p.add_argument("--lessons", type=Path,
                   help="optional director weights from lessons.py with simulated alternatives")
    p.add_argument("--guide", type=Path, help="optional continuation model trained by learning.py")
    p.add_argument("--policy", type=Path, help="optional allocation prior trained by allocation.py")
    p.add_argument(
        "--patterns", type=Path, help="prioritize recurrent one-input effects found by boundaries.py"
    )
    from forest import SPECIAL
    from direction import EXPERIMENTS

    p.add_argument(
        "--omit",
        action="append",
        choices=(*SPECIAL, *EXPERIMENTS, "opening", "resistance", "respawn"),
        default=[],
        help="omit a search family for a matched comparison, repeatable",
    )
    p.add_argument("--policy-mode", choices=["all", "batch", "technique", "inputs"], default="all")
    p.add_argument(
        "--tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="log shared input branches and sample discarded continuations (offline director or exchange default)",
    )
    p.add_argument(
        "--probe-rate",
        type=float,
        default=0.10,
        help="probability per depth of a separate randomized continuation in offline logs",
    )
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    if args.recent is None:
        args.recent = 12 if args.seed is None and args.planner != "basic" and not args.avoid else 0
    if args.recent < 0:
        p.error("--recent must be zero or positive")
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if args.p1 is not None or args.p2 is not None:
        if args.matchup is not None or args.p1 is None or args.p2 is None:
            p.error("Use either --matchup or both --p1 and --p2")
        try:
            args.matchup = roster.fighter(args.p1), roster.fighter(args.p2)
        except argparse.ArgumentTypeError as exc:
            p.error(str(exc))
    args.chars, args.stage = roster.resolve(args.matchup or (2, 18), args.stage, args.seed)
    args.matchup = roster.label(args.chars)
    if args.follow:
        args.viewer = True
    if args.viewer:
        args.live = True
    if args.playback is None:
        # Only the actual playback knows which renders ran and where
        # dynamic objects were allocated. A live viewer already recorded it.
        configured = os.getenv("TAS_DOLPHIN") and os.getenv("TAS_ISO")
        args.playback = "native" if args.viewer or configured else "raw"
    if args.buffer is None:
        args.buffer = 8.0
    if args.tree is None:
        args.tree = args.planner != "basic" and not args.live
    if not 0 <= args.probe_rate <= 1:
        p.error("--probe-rate must be between zero and one")
    if args.lessons and (args.planner != "director" or "review" in args.omit):
        p.error("--lessons requires --planner director with review enabled")
    if args.edits is not None and args.edits < 0:
        p.error("--edits must be zero or positive")
    if args.game_edits is not None and args.game_edits < 0:
        p.error("--game-edits must be zero or positive")
    if args.game_edits and (args.live or args.planner != "director" or "review" in args.omit):
        p.error("--game-edits needs an offline director game with review enabled")
    if (args.tree or args.policy or args.patterns) and args.planner == "basic":
        p.error("--tree, --patterns and --policy require director or exchange")
    if (args.recent or args.avoid) and args.planner == "basic":
        p.error("--recent and --avoid require director or exchange")
    if args.frozen_stadium and args.stage != "POKEMON_STADIUM":
        p.error("--frozen-stadium requires --stage stadium")
    if args.stage != "FOUNTAIN_OF_DREAMS" or args.chars != (2, 18):
        if args.opening not in ("auto", "open"):
            p.error("The explicit pressure and aerial openings use Falcon vs Marth on Fountain")
        if args.planner == "basic":
            args.opening = "open"
    if args.budget is None:
        args.budget = (
            ("fast" if args.chars == (2, 18) or args.planner == "basic" else "broadcast")
            if args.live
            else "standard"
        )
    offline = not args.live and args.planner == "director" and "review" not in args.omit
    if args.retry_plans is None:
        defaults = {"standard": 1, "studio": 2} if offline and args.edits != 0 else {}
        args.retry_plans = defaults.get(args.budget, 0)
    if args.retry_plans < 0 or (args.retry_plans and not offline):
        p.error("--retry-plans must be zero or positive and requires an offline director with review")
    if args.game_edits is None:
        args.game_edits = 2 if offline and args.budget == "studio" and args.edits != 0 else 0
    if not np.isfinite(args.buffer) or args.buffer < 0:
        p.error("--buffer cannot be negative")
    if args.threads > 64:
        p.error("--threads must be 64 or less")
    return args


def save_json(file, document):
    file.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")


def generate(args):
    from replay.codes import load_codes
    load_codes()  # Report missing local playback codes before a long search.
    from broadcast import separate

    with separate(args.viewer, args.threads) as graphics:
        return produce(args, graphics)


def produce(args, graphics):
    from broadcast import Broadcast, clock

    began = clock()

    values = asdict(PRESETS[args.budget])
    for key in ["width", "batch", "variants", "edits", "retry_plans"]:
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    values["start_style"] = "open" if args.no_shield else args.opening
    if values["start_style"] == "open":
        values["opening"] = 0
    budget = Budget(**values)
    match = Match(
        args.seed,
        stage=args.stage,
        chars=args.chars,
        stadium_transformations=args.stage == "POKEMON_STADIUM" and not args.frozen_stadium,
    )
    output = destination(args.out or HERE / "runs" / f"{match.seed}-{args.budget}")
    print("Directory", output, "Match", match, "Budget", budget)
    receipt = dict(
        match=asdict(match),
        budget=asdict(budget),
        threads=args.threads,
        playback=args.playback,
        planner=args.planner,
    )
    if args.game_edits:
        receipt["revision_limit"] = args.game_edits
    if args.live:
        receipt["buffer_seconds"] = args.buffer
    if args.viewer:
        receipt["camera"] = "follow" if args.follow else "game"
    save_json(output / "config.json", receipt)
    t = time.monotonic()
    if args.live and args.planner != "basic" and "overlap" not in args.omit:
        # A glancing-hit query must never invoke the compiler while playing.
        import capsules

        capsules.reader()
    with Engine(match, args.threads) as e:
        if args.live:
            stream = Broadcast(
                match,
                output,
                seconds=args.buffer,
                editable=args.lookahead,
                viewer=args.viewer,
                follow=args.follow,
                start=began,
                graphics=graphics,
            )
            e.scheduler = stream
        else:
            stream = None
        try:
            guide = Guide(args.guide) if args.guide else None
            if guide:
                receipt.update(guide=str(args.guide.resolve()), guide_hash=audit.digest(args.guide))
            taste = Taste(args.taste) if args.taste else None
            if taste:
                receipt.update(taste=str(args.taste.resolve()), taste_hash=audit.digest(args.taste))
            planner = None
            tree = None
            if args.planner != "basic":
                if args.planner == "director":
                    from direction import Planner
                else:
                    from orchestra import Planner

                model = None
                if args.policy:
                    from allocation import Policy

                    model = Policy(args.policy, args.policy_mode)
                    receipt.update(
                        policy=str(args.policy.resolve()),
                        policy_mode=args.policy_mode,
                        policy_hash=audit.digest(args.policy),
                    )
                from variety import Variation, recent

                patterns = None
                if args.patterns:
                    from boundaries import Patterns

                    patterns = Patterns(args.patterns)
                    receipt.update(
                        patterns=str(args.patterns.resolve()), pattern_hash=audit.digest(args.patterns)
                    )
                planner = Planner(args.budget, model=model, omit=args.omit, patterns=patterns)
                if args.lessons:
                    from lessons import Model

                    planner.lessons = Model(args.lessons)
                    receipt.update(lessons=str(args.lessons.resolve()), lessons_hash=audit.digest(args.lessons))
                receipt["omit"] = list(args.omit)
                previous = [*args.avoid, *recent(HERE / "runs", match, args.recent, output.parent)]
                planner.variation = Variation(match, previous)
                receipt["avoid"] = [str(p.resolve()) for p in previous]
                # Keep the tiny outcome records needed to re-run with
                # --seed ... --avoid <this game>/history after old games move.
                for i, entry in enumerate(planner.variation.prior):
                    frozen = output / "history" / f"{i:04d}"
                    frozen.mkdir(parents=True)
                    save_json(frozen / "variety.json", entry)
                if args.tree:
                    from forest import Tree

                    tree = Tree(output, match.seed, probe_rate=0.0 if args.live else args.probe_rate)
            director = Director(
                e,
                np.random.default_rng(match.seed),
                budget,
                output,
                args.verbose,
                guide,
                taste,
                planner=planner,
                tree=tree,
            )
            if args.game_edits:
                import editions

                director, game, receipt["game_edits"] = editions.generate(director, output, args.game_edits)
                planner, tree = director.planner, director.tree
            else:
                game = director.game()
            e.scheduler = None
            duration = time.monotonic() - director.start
            rates = e.rates(duration)
            if planner:
                receipt.update(exchanges=planner.picked, solver_frames=dict(planner.spent))
                if planner.model:
                    receipt["allocation"] = planner.model.stats
            if tree:
                receipt["tree"] = dict(**tree.total, probe_rate=tree.rate)
            print(
                f"Search {duration:.2f}s on {e.threads} worker(s), "
                f"{rates['frames_per_s']:,} frames/s, {rates['lines_per_s']:,} lines/s"
            )
            tape = game.tape()
            if not np.array_equal(portable(tape.copy()), tape):
                raise RuntimeError("Found ambiguous raw stick input in generated tape")
            e.reset()
            before = e.last.copy()
            trace = e.advance(tape)
            if len(trace) != len(tape) or trace[-1].tobytes() != game.end.tobytes():
                raise RuntimeError("Match diverged when replayed from the seed")
            game.verify(trace)
            if director.conflicts:
                receipt["discarded_branches"] = director.conflicts
            receipt["trigger_check"] = events.trigger_audit(trace)
            if receipt["trigger_check"]["missing"]:
                raise RuntimeError(
                    f"Missing prelanding trigger at {receipt['trigger_check']['missing']}"
                )
            if np.count_nonzero(trace.p.stocks[-1]) != 1 or not e.advance(blank(180)).done[-1]:
                raise RuntimeError("Missing game end or unexpected final stocks")
            np.save(output / "inputs.npy", tape)
            receipt.update(
                scenes=director.receipts,
                steps=e.steps,
                attempts=e.attempts,
                search_s=round(duration, 3),
                search_rates=rates,
                input_hash=audit.digest(output / "inputs.npy"),
            )
            if stream:
                receipt["live"] = stream.finish(trace)
                print("Live playback", {k: v for k, v in receipt["live"].items() if k != "batches"})
            # Item type and spawn ID at body impact are separate from the
            # visible articles. A reflected shot may already be gone.
            import item_hits
            import phantoms

            receipt["items"] = item_hits.audit(e, tape, trace, receipt.get("exchanges", []))
            if args.planner == "director":
                import recheck

                receipt["checked"] = recheck.audit(e, tape, planner.picked, director.receipts)
            # A glancing blow can pay out after its source has moved. Do the
            # extra replay only once the viewer has consumed the entire game.
            receipt["phantoms"] = phantoms.observe(e, tape, trace)
            if planner:
                import rhythm

                receipt["pace"] = rhythm.describe(trace, tape, pending=receipt["phantoms"])
            if any("graze" in x for x in receipt.get("exchanges", ())):
                import grazes

                grazes.verify(e, tape, receipt["phantoms"], receipt["exchanges"])
            (output / "events.txt").write_text(
                phantoms.explain(game.history, receipt["phantoms"], receipt["items"]["impacts"])
            )
            if planner:
                from paths import history

                beats = phantoms.attribute(history(before, trace), receipt["phantoms"])
                variation = planner.variation.record(beats, planner.picked)
                save_json(output / "variety.json", variation)
                receipt["signature"] = variation["signature"]
            receipt["precision"] = precision.analyze(e, tape, trace)
            save_json(output / "precision.json", receipt["precision"])
        finally:
            if stream:
                stream.close()
    save_json(output / "search.json", receipt)
    changes = receipt["scenes"][-1]["evidence"].get("timing_changes", [])
    if changes:
        receipt["alternative"] = publish.confirm_alternative(
            match, tape, output, changes[0], args.playback == "verify"
        )
    replay = output / "match.slp"
    if args.viewer and args.playback == "native":
        # The running viewer already captured the native Slippi events.
        # Reuse exactly those bytes when no separate verification was asked for.
        import shutil

        shutil.copyfile(output / "as-seen.slp", replay)
    elif args.playback == "raw":
        publish.write(match, tape, replay)
    else:
        publish.native(match, tape, replay, verify=args.playback == "verify")
    publish.check_inputs(match, tape, replay)
    stats = audit.report(replay, trace=trace, pending=receipt["phantoms"])
    if match.stadium_transformations:
        phase = trace.stadium_phase
        terrain = trace.stadium_type
        changes = np.flatnonzero((np.diff(phase, prepend=0) != 0) | (np.diff(terrain, prepend=5) != 0))
        expected = [(int(trace.frame[i]), int(phase[i]), int(terrain[i])) for i in changes]
        if expected != stats["stadium_events"]:
            raise RuntimeError("Stadium transitions changed during replay export")
        print("Stadium events (frame, phase, terrain)", expected)
    publish.clean(stats)
    print("Metrics", audit.brief(stats))
    receipt.update(
        replay=str(replay),
        statistics=stats,
        replay_hash=audit.digest(replay),
        total_s=round(time.monotonic() - t, 3),
    )
    save_json(output / "receipt.json", receipt)
    print("READY", replay)
    return output


if __name__ == "__main__":
    generate(parse())
