"""Package the input tape with the corresponding native recording from a no-resync playback."""

import sys
from pathlib import Path
from struct import pack

from records import data, records


def master(source, recording, out):
    if Path(out).exists():
        raise FileExistsError(out)
    buf = bytearray(data(source))
    real = data(recording)

    def body(b):
        return [(code, begin, end) for code, begin, end in records(b) if code not in (0x36, 0x10)]

    # Dolphin emits a final stationary update when a moving platform stops.
    # Require agreement on every movement, retaining the exact native event stream.
    def motion(b):
        heights = {}
        for code, i, j in records(b):
            if code == 0x3F:
                key, value = b[i + 5], bytes(b[i + 6 : j])
                if heights.get(key) != value:
                    heights[key] = value
                    yield bytes(b[i:j])

    # Both platforms may update on the same frame, in either port order.
    # Each record includes the frame, platform index and exact float bytes.
    assert sorted(motion(buf)) == sorted(motion(real)), "Fountain platform position differs"
    # A terrain change and an item can be reported in either order on
    # the same tick. Compare each complete record (including the frame)
    # in sequence, then restore Dolphin's native interleaving.
    def stage(b, tag):
        return [bytes(b[i:j]) for code, i, j in records(b) if code == tag]

    assert stage(buf, 0x41) == stage(real, 0x41), "Stadium transformation differs"
    assert stage(buf, 0x40) == stage(real, 0x40), "Dream Land wind differs"
    events = body(buf)
    header = buf[: events[0][1]]
    payload = bytearray()
    stream = iter(e for e in events if e[0] not in (0x3F, 0x40, 0x41))
    for code, s, t in body(real):
        if code in (0x3F, 0x40, 0x41):
            payload.extend(real[s:t])
        else:
            expected, i, j = next(stream)
            assert code == expected
            payload.extend(buf[i:j])
    assert next(stream, None) is None
    header[11:15] = pack(">I", len(header) + len(payload) - 15)
    buf = header + payload + buf[events[-1][2] :]
    frames = 0
    active_frames = [0] * 4
    for (code, i, j), (native, s, t) in zip(body(buf), body(real), strict=True):
        assert code == native and j - i == t - s
        if code == 0x37:
            # Preserve all controller fields including physical triggers and buttons.
            assert buf[i : i + 11] == real[s : s + 11]
            assert buf[i + 25 : i + 49] == real[s + 25 : s + 49]
            assert (
                buf[i + 59 : i + 60] == real[s + 59 : s + 60]
                and buf[i + 64 : j] == real[s + 64 : t]
            )
            buf[i + 11 : i + 25] = real[s + 11 : s + 25]
            buf[i + 60 : i + 64] = real[s + 60 : s + 64]
        elif code == 0x38:
            assert (
                buf[i : i + 10] == real[s : s + 10]
                and buf[i + 22 : i + 26] == real[s + 22 : s + 26]
            )
            if not buf[i + 6]:  # count only leader updates
                active_frames[buf[i + 5]] += 1
            buf[i:j] = real[s:t]
        elif code == 0x3B:
            assert buf[i : i + 38] == real[s : s + 38]
            buf[i:j] = real[s:t]
        elif code == 0x39 and buf[i + 1] == 1 and real[s + 1] == 7:
            # Midgame previews end on playback stop. Keep their export marker.
            assert buf[i + 3 : j] == real[s + 3 : t]
        elif code == 0x39 and buf[i + 1] == 7 and real[s + 1] == 7:
            # A no-contest preview has no input specifying who stopped the game.
            # Preserve Dolphin's reported stop port.
            assert buf[i + 3 : j] == real[s + 3 : t]
            buf[i + 2] = real[s + 2]
        else:
            assert buf[i:j] == real[s:t]
            frames += code == 0x3A
    # Character usage includes the countdown just as in the native recording.
    end = 15 + int.from_bytes(buf[11:15], "big")
    meta = buf[end:]
    # Both TAS runners write one character counter per player. Follow the
    # UBJSON key length so Fox, Marth and mirror matches all work.
    prefix = b"characters{U"
    pos = 0
    for port in range(meta.count(prefix)):
        pos = meta.index(prefix, pos) + len(prefix)
        pos += 1 + meta[pos]
        assert meta[pos] == ord("l")
        pos += 1
        meta[pos : pos + 4] = pack(">i", active_frames[port])
    Path(out).write_bytes(buf[:end] + meta)
    print(frames, "native frames and original inputs saved to", out)


if __name__ == "__main__":
    master(*sys.argv[1:4])
