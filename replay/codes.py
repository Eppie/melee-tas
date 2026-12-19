"""Read the known Slippi 3.18 playback list from a user-supplied local file."""

import hashlib
import os
from pathlib import Path
import struct

EXPECTED = "baabbd77b0bad27158ca58910b871ba870529b0b2b5eab843a4b07f1a9b0cdd0"


def from_replay(path):
    # Even a long game has the split list in its header. Ignore everything
    # after the last packet, including all controller and player metadata.
    with path.open("rb") as f:
        header = f.read(128 * 1024)
    if (
        len(header) < 17
        or header[15] != 0x35
        or header[16] % 3 != 1
        or 16 + header[16] > len(header)
    ):
        raise ValueError("Expected an uncompressed Slippi replay")
    pos = 16 + header[16]
    sizes = {code: n for code, n in struct.iter_unpack(">BH", header[17:pos])}
    parts = bytearray()
    while pos < len(header):
        code = header[pos]
        pos += 1
        n = sizes.get(code)
        if n is None or pos + n > len(header):
            break
        if code == 0x10 and n == 516:
            used, event, last = struct.unpack_from(">HBB", header, pos + 512)
            if event == 0x3D:
                if used > 512:
                    break
                parts.extend(header[pos : pos + used])
                if last:
                    return bytes(parts)
        pos += n
    raise ValueError("Missing or incomplete playback code list")


def load_codes():
    name = os.environ.get("TAS_CODES")
    if not name:
        raise ValueError(
            "Set TAS_CODES to a standard Slippi 3.18 replay or its local code list"
        )
    path = Path(name).expanduser()
    if path.suffix.lower() == ".slp":
        raw = from_replay(path)
    else:
        with path.open("rb") as f:
            raw = f.read(57321)
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError(
            "Expected the standard Slippi 3.18 code list with frozen Stadium"
        )
    return raw
