"""Fast checks for the application boundary. No ISO or Dolphin needed."""

import ctypes
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import peppi_py
import roster
from arena import PAD, lib
import capsules
from melee_sim import native_library_path
from examples.slipstream.demo import INPUTS
from replay import codes


class Release(unittest.TestCase):
    def test_launcher_libraries(self):
        core = Path(os.environ["TAS_SIM"]) / "build/melee_core"
        engine = Path(__file__).resolve().parents[1] / "showmatch"
        if os.environ.get("TAS_FAST") == "1":
            core /= "fast"
            engine = core / "melee-tas"
        library = core / "python-release/libmelee_core.so"
        self.assertEqual(native_library_path(), library.resolve())
        self.assertEqual(Path(lib._name), engine / "engine.so")
        self.assertEqual(Path(capsules.reader()._name), engine / "tas-probes.so")
        # The engine's dynamic linker and the Python wrapper must resolve
        # the same core even when both build directories are populated.
        expected = ctypes.CDLL(str(library))
        self.assertEqual(
            ctypes.cast(lib.msl_api_abi_version, ctypes.c_void_p).value,
            ctypes.cast(expected.msl_api_abi_version, ctypes.c_void_p).value,
        )

    def test_roster(self):
        self.assertEqual(len(roster.DISPLAY), 26)
        self.assertEqual(roster.stage("Big Blue"), "BIG_BLUE")
        for char in roster.DISPLAY:
            self.assertEqual(roster.fighter(roster.DISPLAY[char]), char)
            self.assertEqual(len(roster.attributes(char)), 17)

    def test_tape(self):
        tape = np.load(INPUTS, allow_pickle=False)
        self.assertEqual(tape.shape, (668, 4))
        self.assertEqual(tape.dtype, PAD)
        self.assertEqual(tape[:, 2:].tobytes().strip(b"\0"), b"")

    def test_split_codes(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "input.slp"
            header = bytes(15) + struct.pack(">BBBH", 0x35, 4, 0x10, 516)

            def packet(s, last):
                return (
                    b"\x10"
                    + s.ljust(512, b"\0")
                    + struct.pack(">HBB", len(s), 0x3D, last)
                )

            f.write_bytes(header + packet(b"ab", 0) + packet(b"cd", 1))
            self.assertEqual(codes.from_replay(f), b"abcd")
            with (
                patch.dict(os.environ, TAS_CODES=str(f)),
                self.assertRaises(ValueError),
            ):
                codes.load_codes()
            f.write_bytes(header + packet(b"ab", 0))
            with self.assertRaises(ValueError):
                codes.from_replay(f)

    def test_parser(self):
        from importlib.metadata import version

        self.assertEqual(version("peppi-py-vladfi"), "0.9.2")
        self.assertTrue(callable(peppi_py.read_slippi))
