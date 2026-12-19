"""Stage geometry for targeting proposals. The game decides actual contacts."""

from dataclasses import dataclass
from melee_sim import Stage


@dataclass(frozen=True)
class Layout:
    edge: float
    side: float
    top: float
    bottom: float
    platform_y: float
    platform_ends: tuple[float, ...]
    top_platform: tuple[float, float] | None = None
    left_side: float | None = None
    live_floors: bool = False

    @property
    def offset(self):
        """Shift the search's horizontal recovery margins with the ledge."""
        return self.edge - FOUNTAIN.edge


# Rounded horizontal search targets and blast zones from melee.stages.
FOUNTAIN = Layout(63.35, 198.75, 202.5, -146.25, 42.75, (14.35, 20.9, 49.6))
STADIUM = Layout(87.75, 230, 180, -111, 25, (25, 55))
YOSHIS = Layout(56, 173.6, 168, -91, 23.45, (28, 59.5), (15.75, 42), -175.7)
DREAM = Layout(77.2713, 255, 250, -123, 30.24, (31.7, 63.07), (19.0, 51.425))
BATTLEFIELD = Layout(68.4, 224, 200, -108.8, 27.2, (20.0, 57.6), (18.8, 54.4))
DESTINATION = Layout(85.5657, 246, 188, -140, 0, ())

# Big Blue's opening Flyer extends from x=-64.6 to 67.1. This is only a
# steering reference. Contacts follow the live cars, track and Flyer.
# Stage_GetBlastZone*Offset includes the +30 vertical camera offset.
BIG_BLUE = Layout(66, 152.5, 195, -205, 0, ())


def terrain(edge, left, right, top, bottom):
    return Layout(edge, right, top, bottom, 0, (), left_side=left, live_floors=True)


# World-space blast limits from the opening frame, including the stage camera
# offset. The edge is a rounded horizontal search radius around the main
# playing area. On walk-offs it stops inside the blast line. The pilots use
# current collision lines for individual platforms, slopes and moving floors.
STAGES = {
    Stage.FOUNTAIN_OF_DREAMS: FOUNTAIN,
    Stage.POKEMON_STADIUM: STADIUM,
    Stage.YOSHIS_STORY: YOSHIS,
    Stage.BIG_BLUE: BIG_BLUE,
    Stage.DREAM_LAND_N64: DREAM,
    Stage.BATTLEFIELD: BATTLEFIELD,
    Stage.FINAL_DESTINATION: DESTINATION,
    Stage.PEACHS_CASTLE: terrain(96, -225, 225, 267.5, -12.5),
    Stage.KONGO_JUNGLE: terrain(54, -160, 180, 169, -136),
    Stage.BRINSTAR: terrain(53, -200, 200, 210, -135),
    Stage.CORNERIA: terrain(128, -257.34, 244.86, 454.05, 151.49),
    Stage.ONETT: terrain(157, -190.58, 180, 202.5, -66.6),
    Stage.MUTE_CITY: terrain(48, -210, 210, 201, -99),
    Stage.RAINBOW_CRUISE: terrain(70, -168.3, 184.8, 198, -66),
    Stage.JUNGLE_JAPES: terrain(104, -222.54, 239.84, 244.79, -70.58),
    Stage.GREAT_BAY: terrain(101, -207, 198, 193.5, -79.2),
    Stage.HYRULE_TEMPLE: terrain(225, -315, 315, 207, -257.4),
    Stage.BRINSTAR_DEPTHS: terrain(95, -210.31, 196.27, 181.64, -127.74),
    Stage.YOSHIS_ISLAND: terrain(98, -161.5, 153, 130.9, -68),
    Stage.GREEN_GREENS: terrain(104, -193.5, 194.25, 147.75, -126.75),
    Stage.FOURSIDE: terrain(120, -255.6, 230.3, 190, -139.76),
    Stage.MUSHROOM_KINGDOM: terrain(145, -170, 170, 164.05, -95.2),
    Stage.MUSHROOM_KINGDOM_II: terrain(125, -149.8, 149.8, 169.4, -79.8),
    Stage.VENOM: terrain(94, -226.8, 226.8, 170.1, -159.3),
    Stage.POKE_FLOATS: terrain(100, -163, 163, 152.25, -101),
    Stage.ICICLE_MOUNTAIN: terrain(97, -133, 133, 140, -126),
    Stage.FLAT_ZONE: terrain(90, -110, 110, 85, -96.15),
    Stage.YOSHIS_ISLAND_N64: terrain(69, -213, 316, 217, -93),
    Stage.KONGO_JUNGLE_N64: terrain(71, -224, 224, 230, -130),
}


def layout(sample):
    return STAGES[Stage(sample.stage_id)] if sample.stage_id else FOUNTAIN


def fountain_height(raw):
    """The Slippi field is the stage controller's translation. Apply
    the platform joint's scale and origin for world-space targeting."""
    return raw * 0.75 + 1.125


# Flat, pass-through surfaces measured with capsules.surfaces on settled
# transformations. Fire's long line varies by a few thousandths. Its shorter
# tree ledges are separated by a solid floor, so omit their inside ends.
# The terrain solver handles slopes, moving collision and solid walls.
STADIUM_SHELVES = {
    3: ((7.75, 53.75, 26.003),),
    4: ((-33.75, -3.75, 53.0), (-15.75, 14.25, 29.25)),
    6: ((-35.5, -19.75, 52.5), (-31.5, -15.0, 21.0), (-1.25, 22.5, 27.75)),
    9: ((7.5, 32.5, 20.0), (42.5, 67.5, 35.0)),
}
RANDALL_HALF_WIDTH = 5.95


def fixed(stage):
    if stage == FOUNTAIN:
        yield (-14.25, 14.25, 42.75)
        return
    if stage == DREAM:
        # The left platform is both shorter and slightly lower.
        yield (-61.393, -31.725, 30.142)
        yield (31.704, 63.075, 30.243)
        yield (-19.018, 19.017, 51.425)
        return
    if stage.platform_ends:
        inner, outer = stage.platform_ends
        yield (-outer, -inner, stage.platform_y)
        yield (inner, outer, stage.platform_y)
    if stage.top_platform:
        half, y = stage.top_platform
        yield (-half, half, y)


def stadium_base(sample):
    """An announced transformation leaves the old floor in play until phase four.

    When a return to normal is announced the observation contains only the
    destination. Defer to the live collision solver until it has settled.
    """
    kind, phase = sample.stadium_type, sample.stadium_phase
    return (kind == 0) | ((kind == 5) & (phase == 0)) | ((kind != 5) & ((phase == 2) | (phase == 3)))


def platforms(sample):
    """Flat platform endpoints (left, right, height) in world units."""
    stage = layout(sample)
    if stage == FOUNTAIN:
        for i, raw in ((-1, sample.left), (1, sample.right)):
            y = float(fountain_height(raw))
            if y > 1.2:
                yield (*sorted((21.0 * i, 49.5 * i)), y)
    if stage == YOSHIS and sample.cloud_y < 0:
        x = float(sample.cloud_x)
        yield (x - RANDALL_HALF_WIDTH, x + RANDALL_HALF_WIDTH, float(sample.cloud_y))
    if stage == STADIUM and not stadium_base(sample):
        if sample.stadium_phase == 0:
            yield from STADIUM_SHELVES.get(int(sample.stadium_type), ())
        return
    yield from fixed(stage)


def below(samples, x, y, *, allow=2.0, stage=None):
    """Likely landing height for steering. Vectorized over future samples."""
    import numpy as np

    if stage is None:
        stage = layout(samples)
    if stage.live_floors:
        # Each singles sample carries one live support height per fighter.
        # Resolve projected coordinates against the closer fighter as well.
        a, b = samples.p[..., 0], samples.p[..., 1]
        d0 = np.abs(x - a["pos_x"]) + np.abs(y - a["pos_y"])
        d1 = np.abs(x - b["pos_x"]) + np.abs(y - b["pos_y"])
        return np.where(d0 <= d1, samples.left, samples.right)
    ax = np.abs(x)
    floor = np.zeros_like(ax)
    if stage == FOUNTAIN:
        side = fountain_height(np.where(x > 0, samples.right, samples.left))
        floor = np.where((ax > 20.2) & (ax < 50.3) & (side > 1.2) & (y + allow >= side), side, floor)
        return np.where((ax < 15) & (y + allow >= 42.75), 42.75, floor)
    if stage == YOSHIS:
        cloud = (
            (samples.cloud_y < 0)
            & (np.abs(x - samples.cloud_x) < RANDALL_HALF_WIDTH + 0.75)
            & ((ax > stage.edge) | (y + allow < 0))
            & (y + allow >= samples.cloud_y)
        )
        floor = np.where(cloud, samples.cloud_y, floor)
    if stage == STADIUM:
        base = stadium_base(samples)
        inner, outer = stage.platform_ends
        on = (ax > inner - 1) & (ax < outer + 1) & (y + allow >= stage.platform_y)
        floor = np.where(base & on, stage.platform_y, floor)
        if not np.all(base):
            for kind, levels in STADIUM_SHELVES.items():
                active = (samples.stadium_phase == 0) & (samples.stadium_type == kind)
                if np.any(active):
                    for left, right, height in levels:
                        near = (x >= left - 1) & (x <= right + 1) & (y + allow >= height)
                        floor = np.where(active & near & (height > floor), height, floor)
        return floor
    for left, right, height in fixed(stage):
        near = (x > left - 0.75) & (x < right + 0.75) & (y + allow >= height)
        floor = np.where(near & (height > floor), height, floor)
    return floor


def targets_header():
    """Export the same landing regions for the per-frame controller pilots."""
    out = [
        "/* Generated by geometry.py --write. Positions are steering targets. */",
        f"#define RANDALL_HALF_WIDTH {RANDALL_HALF_WIDTH}f",
        "typedef struct { float left, right, height; } Shelf;",
        "",
    ]
    out.append("static const struct { float edge; int live_floors; } stage_targets[UINT8_MAX + 1] = {")
    for key, stage in sorted(STAGES.items()):
        out.append(f"  [MSL_STAGE_{key.name}] = {{{float(stage.edge)}f, {int(stage.live_floors)}}},")
    out.extend(["};", ""])
    groups = [(s.name, tuple(fixed(stage))) for s, stage in STAGES.items()]
    groups.extend((f"STADIUM_{k}", v) for k, v in STADIUM_SHELVES.items())
    for name, group in groups:
        if not group:
            continue
        out.append(f"static const Shelf shelves_{name}[] = {{")
        for lft, rgt, height in group:
            out.append(f"  {{{float(lft)}f, {float(rgt)}f, {float(height)}f}},")
        out.append("};")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="update shelves.h for the C worker")
    if parser.parse_args().write:
        Path(__file__).with_name("shelves.h").write_text(targets_header())
    else:
        print(targets_header(), end="")
