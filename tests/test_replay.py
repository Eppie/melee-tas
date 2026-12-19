"""Slippi 3.18 post updates from raw and live simulator exports."""

import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import peppi_py

from arena import Match
from examples.slipstream.demo import INPUTS, MATCH
from melee_sim import Stage, dtypes
import publish
import showmatch
from replay import slp_writer as slp
from theater import GrowingReplay
from versus_playback import cases, controller_inputs
from viewer.records import records


class PlaybackSelection(unittest.TestCase):
    def test_use_native_recording_when_available_and_respect_overrides(self):
        with patch.dict(os.environ, {"TAS_DOLPHIN": "", "TAS_ISO": ""}):
            self.assertEqual(showmatch.parse([]).playback, "raw")
            self.assertEqual(showmatch.parse(["--viewer"]).playback, "native")
            os.environ["TAS_DOLPHIN"] = "/path/to/dolphin"
            self.assertEqual(showmatch.parse([]).playback, "raw")
            os.environ["TAS_ISO"] = "/path/to/disc.iso"
            self.assertEqual(showmatch.parse([]).playback, "native")
            for mode in ("raw", "native", "verify"):
                self.assertEqual(showmatch.parse(["--playback", mode]).playback, mode)


class ReplayMetadata(unittest.TestCase):
    def test_character_usage_counts_each_post_update(self):
        writer = slp.SlpWriter(32, [slp.PlayerSpec(19), slp.PlayerSpec(10)], gecko_list=bytes(8))
        pre = np.zeros((), dtypes.replay_pre_frame)
        post = np.zeros((), dtypes.replay_post_frame)
        players = np.zeros(2, dtypes.gamestate_player_dtype())
        followers = np.zeros_like(players)
        pre["leaders"]["present"][:2] = post["leaders"]["present"][:2] = 1
        players["present"] = 1
        followers["char_id"][1] = 11
        for i, char in enumerate([19, 7, 7]):
            players["char_id"] = [char, 10]
            # Nana has a separate update on the leader's port until she sleeps.
            pre["followers"]["present"][1] = post["followers"]["present"][1] = i < 2
            followers["present"][1] = i < 2
            writer.write_frame(i - 123, 0, pre, post, players, followers)
        with TemporaryDirectory() as temp:
            replay = Path(temp) / "counts.slp"
            writer.save(replay, slp.END_NO_CONTEST, [0, 1])
            players = peppi_py.read_slippi(str(replay)).metadata["players"]
        self.assertEqual(players["0"]["characters"], {"19": 1, "7": 2})
        self.assertEqual(players["1"]["characters"], {"10": 3, "11": 2})

    def test_comparison_distinguishes_render_and_gameplay_flags(self):
        writer = slp.SlpWriter(32, [slp.PlayerSpec(1), slp.PlayerSpec(18)], gecko_list=bytes(8))
        pre = np.zeros((), dtypes.replay_pre_frame)
        post = np.zeros((), dtypes.replay_post_frame)
        slots = np.zeros(2, dtypes.gamestate_player_dtype())
        slots["char_id"] = [1, 18]
        slots["present"] = pre["leaders"]["present"][:2] = post["leaders"]["present"][:2] = 1
        writer.write_frame(-123, 0, pre, post, slots)
        post["leaders"]["state_flags"][0, 4] = 0x80
        for frame in (-122, -121):
            writer.write_frame(frame, 0, pre, post, slots)
        raw = writer.finish(slp.END_NO_CONTEST, [0, 1])
        start, edge, after = [i for tag, i, _ in records(raw)
                              if tag == slp.POST_FRAME and raw[i + 5] == 0]
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.slp", Path(tmp) / "b.slp"
            a.write_bytes(raw)
            edited = bytearray(raw)
            edited[edge + 42] ^= 0x80
            b.write_bytes(edited)
            self.assertEqual(publish.compare_states(a, b)["visibility_differences"], 1)
            edited[after + 42] ^= 0x80
            b.write_bytes(edited)
            with self.assertRaisesRegex(ValueError, "P1 flags 5 differs at frame -121"):
                publish.compare_states(a, b)
            edited = bytearray(raw)
            edited[start + 42] ^= 0x80
            b.write_bytes(edited)
            with self.assertRaisesRegex(ValueError, "P1 flags 5 differs at frame -123"):
                publish.compare_states(a, b)
            for offset, label in ((42, "flags 5"), (51, "l_cancel"), (31, "combo_count")):
                edited = bytearray(raw)
                edited[start + offset] ^= 1
                b.write_bytes(edited)
                with self.assertRaisesRegex(ValueError, f"P1 {label} differs at frame -123"):
                    publish.compare_states(a, b)

    def test_action_words_preserve_bits_and_only_accept_native_object_references(self):
        writer = slp.SlpWriter(32, [slp.PlayerSpec(16), slp.PlayerSpec(12)], gecko_list=bytes(8))
        pre = np.zeros((), dtypes.replay_pre_frame)
        post = np.zeros((), dtypes.replay_post_frame)
        slots = np.zeros(2, dtypes.gamestate_player_dtype())
        slots["char_id"] = [16, 12]
        slots["action_id"] = [351, 364]
        slots["present"] = pre["leaders"]["present"][:2] = post["leaders"]["present"][:2] = 1
        for frame, word in enumerate((0x80000000, 0x7F812345, 0x80000001), -123):
            post["leaders"]["misc_as"][0] = word
            writer.write_frame(frame, 0, pre, post, slots)
        raw = writer.finish(slp.END_NO_CONTEST, [0, 1])
        starts = [i for tag, i, _ in records(raw) if tag == slp.POST_FRAME]
        self.assertEqual([struct.unpack_from(">I", raw, i + 43)[0] for i in starts],
                         [0x80000000, 0, 0x7F812345, 0, 0x80000001, 0])
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.slp", Path(tmp) / "b.slp"
            a.write_bytes(raw)
            native = bytearray(raw)
            struct.pack_into(">I", native, starts[1] + 43, 0x8107A3C0)
            b.write_bytes(native)
            self.assertEqual(publish.compare_states(a, b)["object_addresses"], 1)
            for index, wrong in ((0, 0), (2, 0x7FC12345), (1, 5), (1, 0x8107A3C1)):
                edited = bytearray(raw)
                struct.pack_into(">I", edited, starts[index] + 43, wrong)
                b.write_bytes(edited)
                with self.assertRaisesRegex(ValueError, "misc_as differs"):
                    publish.compare_states(a, b)


@unittest.skipUnless(
    os.environ.get("TAS_CODES") and (Path(os.environ.get("MSL_DATA_DIR", "data")) / "raw/GrBb.dat").is_file(),
    "Set TAS_CODES and run make setup to test raw SLP export",
)
class ReplayExport(unittest.TestCase):
    def test_versus_camera_and_motion_words(self):
        # No-resync Dolphin observations. Generate the full tape before
        # slicing because port two continues the same RNG stream.
        visibility = {
            23: [(1, 206, 0), (1, 214, 1)],
            25: [(0, 222, 0), (0, 301, 1)],
            17: [(1, 5070, 0), (1, 5083, 0)],
        }
        words = {
            12: [(1, 696, 0x80000000), (0, 2413, 0)],  # Confusion and Thunder
            16: [(0, 2332, 1), (0, 3259, 0x625)],     # Dark Dive
            29: [(0, 577, 0x4000), (1, 577, 0x960012)],  # Falcon Dive and Stone
        }
        for match in cases(193847, 12):
            stage = int(Stage[match.stage])
            samples = visibility.get(stage, []) + words.get(stage, [])
            if not samples:
                continue
            with self.subTest(stage=stage), TemporaryDirectory() as tmp:
                path = Path(tmp) / "actions.slp"
                last = max(frame for _, frame, _ in samples)
                tape = controller_inputs(match, 5600)[:last + 123]
                publish.write(match, tape, path, no_contest=True)
                ports = peppi_py.read_slippi(str(path)).frames.ports
                for port, frame, expected in visibility.get(stage, []):
                    flags = ports[port].leader.post.state_flags[4]
                    self.assertEqual(flags[frame + 123].as_py() >> 7, expected)
                for port, frame, expected in words.get(stage, []):
                    bits = np.asarray(ports[port].leader.post.misc_as).view(np.uint32)
                    self.assertEqual(bits[frame + 123], expected)

    def test_slipstream_post_frames_and_live_stream(self):
        rows = np.load(INPUTS, allow_pickle=False)
        with TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.slp"
            publish.write(MATCH, rows, raw, no_contest=True)
            game = publish.check_inputs(MATCH, rows, raw)
            live_path = Path(temp) / "live.slp"
            live = GrowingReplay(MATCH, live_path)
            try:
                live.append(rows[:220])
                live.append(rows[220:])
            finally:
                live.close()
            buf = raw.read_bytes()
            # The in-progress file leaves the raw length open and ends
            # before the game-end event and metadata.
            end = 15 + int.from_bytes(buf[11:15], "big") - 1 - slp.PAYLOAD_SIZES[slp.GAME_END]
            self.assertEqual(live_path.read_bytes()[15:], buf[15:end])

        # Reference from no-resync Dolphin playback, including the trade.
        falcon, fox = [port.leader.post for port in game.frames.ports]
        for player, expected in ((falcon, [40, 81, 172]), (fox, [54, 198])):
            self.assertEqual((np.flatnonzero(np.asarray(player.l_cancel) == 1) - 123).tolist(), expected)
        self.assertAlmostEqual(falcon.state_age[123 - 37].as_py(), 3.5151515)
        i = 123 + 460
        for player, expected in ((falcon, (538, 14, 1, 1, 178)), (fox, (13, 15, 1, 0, 179))):
            self.assertEqual(tuple(getattr(player, k)[i].as_py() for k in (
                "ground", "last_attack_landed", "combo_count", "last_hit_by", "animation_index"
            )), expected)
        ids = [struct.unpack_from(">HH", buf, start + 81)
               for code, start, _ in records(buf)
               if code == slp.POST_FRAME and struct.unpack_from(">i", buf, start + 1)[0] == 460]
        self.assertEqual(ids, [(121, 122), (118, 123)])

    def test_doubles_keeps_nana_on_the_correct_port(self):
        match = Match(57219, "FINAL_DESTINATION", (18, 10, 1, 7),
                      teams=(0, 1, 0, 1), friendly_fire=True)
        rows = controller_inputs(match, 800)
        with TemporaryDirectory() as temp:
            raw = Path(temp) / "teams.slp"
            publish.write(match, rows, raw, no_contest=True)
            game = publish.check_inputs(match, rows, raw)
        i = 123 + 387
        self.assertEqual([p.leader.post.animation_index[i].as_py() for p in game.frames.ports],
                         [303, 300, 2, 2])
        nana = game.frames.ports[1].follower.post
        self.assertEqual(nana.animation_index[i].as_py(), 314)
        self.assertEqual([f[i].as_py() for f in nana.state_flags], [132, 0, 0, 0, 8])
        self.assertEqual(game.metadata["players"]["1"]["characters"], {"10": 801, "11": 801})
