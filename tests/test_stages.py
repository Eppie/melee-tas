"""Stage selection, steering and rollout replay on the TAS simulator."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import capsules
import geometry
from arena import Engine, Match, blank
from melee_sim import Character, EnvBatch, Stage
import proposals
import publish
import roster
from versus_playback import cases, controller_inputs


class StageSelection(unittest.TestCase):
    def test_all_stage_names_and_slippi_ids(self):
        self.assertEqual({int(s) for s in Stage}, {*range(2, 21), *range(22, 26), *range(27, 33)})
        self.assertEqual(set(geometry.STAGES), set(Stage))
        for stage in Stage:
            for spelling in (stage.name, roster.STAGE_NAMES[stage], str(int(stage))):
                self.assertEqual(roster.stage(spelling), stage.name)
        for invalid in ("-4", "2.0", "21", "26", "33", "unknown", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                roster.stage(invalid)

    def test_aliases_and_seeded_draw(self):
        self.assertEqual(roster.stage("yoshis"), "YOSHIS_STORY")
        self.assertEqual(roster.stage("Yoshi’s Island"), "YOSHIS_ISLAND")
        self.assertEqual(roster.stage("Yoshi's Island 64"), "YOSHIS_ISLAND_N64")
        self.assertEqual(roster.stage("Kongo Jungle"), "KONGO_JUNGLE")
        self.assertEqual(roster.stage("Kongo Jungle 64"), "KONGO_JUNGLE_N64")
        self.assertEqual(roster.stage("Poké Floats"), "POKE_FLOATS")
        self.assertEqual(roster.stage("Temple"), "HYRULE_TEMPLE")
        self.assertEqual(roster.stage("Mushroom Kingdom 2"), "MUSHROOM_KINGDOM_II")
        self.assertEqual(roster.resolve((None, None), "random", 671513), ((2, 18), "YOSHIS_STORY"))
        self.assertEqual(roster.resolve((None, None), "random", 0), ((23, 5), "POKEMON_STADIUM"))
        self.assertEqual(roster.TOURNAMENT_STAGES, (
            "BATTLEFIELD", "DREAM_LAND_N64", "FINAL_DESTINATION",
            "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM", "YOSHIS_STORY",
        ))
        draw = {roster.resolve((1, 18), roster.stage("random-all"), i)[1] for i in range(512)}
        self.assertEqual(draw, set(roster.VERSUS_STAGES))

    def test_playback_rotation_and_pads(self):
        matches = list(cases(927401, 4))
        self.assertEqual(matches, list(cases(927401, 4)))
        self.assertEqual([m.stage for m in matches], [s.name for s in Stage])
        for port in (0, 1):
            self.assertEqual({m.chars[port] for m in matches}, set(Character))
        for match in matches:
            self.assertNotEqual(*match.chars)
            self.assertEqual(match.stadium_transformations, match.stage == "POKEMON_STADIUM")
        pads = controller_inputs(matches[0], 500)
        np.testing.assert_array_equal(pads, controller_inputs(matches[0], 500))
        np.testing.assert_array_equal(pads[:123], blank(123))
        np.testing.assert_array_equal(pads[:, 2:], blank(500)[:, 2:])
        for x, y in ((pads.main_x, pads.main_y), (pads.c_x, pads.c_y)):
            self.assertLessEqual(np.hypot(x.astype(float), y).max(), 80)

    def test_worker_targets_match_python(self):
        header = Path(geometry.__file__).with_name("shelves.h")
        self.assertEqual(header.read_text(), geometry.targets_header())


@unittest.skipUnless(
    (Path(os.environ.get("MSL_DATA_DIR", "data")) / "raw/GrCn.dat").is_file(),
    "Run make setup to test the Versus archives",
)
class StageRollouts(unittest.TestCase):
    def test_birdo_egg_bounces_before_disappearing(self):
        # In NTSC 1.02 egg 7 bounces on 1473 and lasts through 1529.
        # Losing the collision callback's return value removes it on 1474.
        match = Match(193847, "MUSHROOM_KINGDOM_II", (Character.MARIO, Character.FALCON), stocks=12)
        tape = controller_inputs(match, 5600)[:1530 + 123]
        with EnvBatch(1, length=len(tape), action_format="raw") as env:
            env.configure_match(config=match.config())
            env.reset_all()
            env.raw_action_view["players"][:, 0] = tape
            for _ in tape:
                env.step()
            items = env.gamestate_view["items"][:, 0]
            frames, slots = np.nonzero(
                (items["exists"] != 0) & (items["type"] == 236) & (items["spawn_id"] == 7)
            )
            np.testing.assert_array_equal(frames - 123, np.arange(1445, 1530))
            np.testing.assert_array_equal(items["state"][frames, slots], frames - 123 >= 1473)

    @unittest.skipUnless(os.environ.get("TAS_CODES"), "Set TAS_CODES to exercise SLP export")
    def test_tied_stock_preview_credits_marths_ko(self):
        # NTSC 1.02 Fourside. Both players lose two stocks, but only Marth
        # earns a KO. The no-contest standings place him first.
        match = Match(671513, "FOURSIDE", (1, 18))
        rng = np.random.default_rng(198)
        tape = blank(2400)
        for port in tape.T[:2]:
            for tick in range(123, len(port), 9):
                x = rng.choice([-55, 0, 55, -80, 80])
                y = rng.choice([-65, 0, 0, 0, 65, 80])
                scale = 80 / max(80, np.hypot(x, y))
                port["main_x"][tick:tick+9] = int(x * scale)
                port["main_y"][tick:tick+9] = int(y * scale)
                port["buttons"][tick] = rng.choice([0, 0, 0, 256, 1024, 512, 32])
                port["c_y"][tick+2:tick+4] = rng.choice([-80, 0, 0, 0, 80])
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "tied.slp"
            _, stocks = publish.write(match, tape, out, no_contest=True)
            self.assertEqual(stocks, (2, 2))
            game = publish.check_inputs(match, tape, out)
            self.assertEqual([p.placement for p in game.end.players], [1, 0])

    def check_leave_floor(self, seed, stocks, frames, stage, tick, actions):
        match = next(m for m in cases(seed, stocks) if m.stage == stage.name)
        tape = controller_inputs(match, frames)
        # Row zero steps from frame -123 to -122. Save during the slide
        # or fade, then replay through the first airborne frame.
        start = tick + 122 - 36
        window = tape[start:start + 48]
        with Engine(match, threads=1) as engine:
            engine.advance(tape[:start])
            saved = engine.save()
            checkpoint = engine.checkpoint()
            trace = engine.advance(window)
            self.assertEqual(trace.frame[36], tick)
            np.testing.assert_array_equal(trace.p.action_id[35:37, 0], actions)
            np.testing.assert_array_equal(trace.p.on_ground[35:37, 0], [1, 0])
            engine.rollback(checkpoint)
            self.assertEqual(engine.advance(window).tobytes(), trace.tobytes())
        with Engine(match, threads=1) as restored:
            restored.restore(saved)
            self.assertEqual(restored.advance(window).tobytes(), trace.tobytes())

    def test_kirby_stone_slides_off_onett_roof(self):
        self.check_leave_floor(927401, 4, 2400, Stage.ONETT, 2265, [394, 397])

    def test_young_link_drops_as_rainbow_cruise_platform_fades(self):
        self.check_leave_floor(740239, 8, 4800, Stage.RAINBOW_CRUISE, 3547, [350, 353])

    def test_all_stage_openings(self):
        # Exercise the same scripts as the generator. Replay the actual pads
        # after rollback so any worker-only changes to game state fail here.
        with TemporaryDirectory() as tmp:
            for stage in Stage:
                with self.subTest(stage=stage.name):
                    match = Match(671513, roster.stage(stage.name), (1, 18))
                    with Engine(match, threads=2) as e:
                        countdown = blank(123)
                        e.advance(countdown)
                        checkpoint = e.checkpoint()
                        layout = geometry.layout(e.now)
                        if layout.live_floors:
                            np.testing.assert_allclose(
                                capsules.blast_zones(e),
                                [layout.left_side, layout.side, layout.top, layout.bottom],
                                atol=0.01, rtol=0,
                            )
                            for j, floor in enumerate((e.now.left, e.now.right)):
                                p = e.last.p[0, j]
                                self.assertAlmostEqual(float(p.pos_y), float(floor), delta=0.05)
                                self.assertEqual(geometry.below(e.now, p.pos_x, p.pos_y), floor)
                        pads = blank(6, 90)
                        scripts = proposals.propose(np.random.default_rng(47), len(pads))
                        scripts.objective[3:] = proposals.RECOVER
                        trace, counts = e.run(pads, scripts=scripts)
                        self.assertTrue(np.all(counts == 90))
                        for i in (0, 4):
                            e.rollback(checkpoint)
                            played = e.advance(pads[i])
                            self.assertEqual(played.tobytes(), trace[i].tobytes())
                    if os.environ.get("TAS_CODES"):
                        tape = np.concatenate([countdown, pads[0]])
                        out = Path(tmp) / f"{stage.name}.slp"
                        publish.write(match, tape, out, no_contest=True)
                        publish.check_inputs(match, tape, out)
