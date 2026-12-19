"""Public, seed-stable names for the simulator's singles roster and stages."""

import argparse
import functools
import json
import os
from pathlib import Path
import random
import re
import unicodedata
from melee_sim import Character, Stage


def compact(text):
    decoded = unicodedata.normalize("NFKD", text.strip().casefold())
    return "".join(c for c in decoded if c.isascii() and c.isalnum())


DISPLAY = {int(c): c.name.replace("_", " ").title() for c in Character}
DISPLAY.update({2: "Captain Falcon", 21: "Dr. Mario", 24: "Mr. Game & Watch"})
SHORT = dict(DISPLAY)
SHORT.update(
    {2: "Falcon", 3: "DK", 10: "Climbers", 15: "Puff", 20: "Young Link", 24: "G&W", 25: "Ganon"}
)
NAMES = {compact(c.name): int(c) for c in Character}
NAMES.update({compact(name): i for i, name in DISPLAY.items()})
NAMES.update({compact(name): i for i, name in SHORT.items()})
NAMES.update(
    {
        "captfalcon": 2,
        "cptfalcon": 2,
        "cf": 2,
        "donkeykong": 3,
        "doc": 21,
        "doctor": 21,
        "doctormario": 21,
        "iceclimber": 10,
        "ics": 10,
        "ic": 10,
        "popo": 10,
        "gameandwatch": 24,
        "mrgameandwatch": 24,
        "mrgamewatch": 24,
        "gaw": 24,
        "gnw": 24,
        "mgw": 24,
        "mrgw": 24,
        "yl": 20,
        "jiggs": 15,
        "gannon": 25,
        "random": None,
    }
)
# This order is part of the seeded draw used by existing archives.
TOURNAMENT_STAGES = (
    "BATTLEFIELD", "DREAM_LAND_N64", "FINAL_DESTINATION",
    "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM", "YOSHIS_STORY",
)
VERSUS_STAGES = tuple(s.name for s in Stage)
STAGE_NAMES = {s: s.name.replace("_", " ").title() for s in Stage}
STAGE_NAMES.update({
    Stage.FOUNTAIN_OF_DREAMS: "Fountain of Dreams",
    Stage.POKEMON_STADIUM: "Pokémon Stadium",
    Stage.PEACHS_CASTLE: "Princess Peach's Castle",
    Stage.YOSHIS_STORY: "Yoshi's Story",
    Stage.YOSHIS_ISLAND: "Yoshi's Island",
    Stage.MUSHROOM_KINGDOM_II: "Mushroom Kingdom II",
    Stage.POKE_FLOATS: "Poké Floats",
    Stage.YOSHIS_ISLAND_N64: "Yoshi's Island N64",
})
STAGES = {compact(s.name): s.name for s in Stage}
STAGES.update({compact(label): s.name for s, label in STAGE_NAMES.items()})
STAGES.update({str(int(s)): s.name for s in Stage})
STAGES.update(
    {
        "fod": "FOUNTAIN_OF_DREAMS",
        "fountain": "FOUNTAIN_OF_DREAMS",
        "ps": "POKEMON_STADIUM",
        "stadium": "POKEMON_STADIUM",
        "ys": "YOSHIS_STORY",
        "yoshi": "YOSHIS_STORY",
        "yoshis": "YOSHIS_STORY",
        "dl": "DREAM_LAND_N64",
        "dl64": "DREAM_LAND_N64",
        "dreamland": "DREAM_LAND_N64",
        "bf": "BATTLEFIELD",
        "fd": "FINAL_DESTINATION",
        "final": "FINAL_DESTINATION",
        "peachcastle": "PEACHS_CASTLE",
        "temple": "HYRULE_TEMPLE",
        "mushroomkingdom1": "MUSHROOM_KINGDOM",
        "mushroomkingdomi": "MUSHROOM_KINGDOM",
        "mushroomkingdom2": "MUSHROOM_KINGDOM_II",
        "yoshisisland64": "YOSHIS_ISLAND_N64",
        "yoshis64": "YOSHIS_ISLAND_N64",
        "kongojungle64": "KONGO_JUNGLE_N64",
        "kongo64": "KONGO_JUNGLE_N64",
        "dreamland64": "DREAM_LAND_N64",
        "random": "random",
        "randomall": "random-all",
    }
)


def fighter(arg):
    try:
        return NAMES[compact(arg)]
    except KeyError as ex:
        raise argparse.ArgumentTypeError(
            f"Unknown fighter {arg!r}. Choose one of "
            + ", ".join(sorted(DISPLAY.values()))
            + " or random"
        ) from ex


def stage(arg):
    try:
        name = compact(arg)
        return STAGES[arg.strip() if name.isdigit() else name]
    except KeyError as ex:
        raise argparse.ArgumentTypeError(
            f"Unknown stage {arg!r}. Use a Versus stage name or Slippi ID, "
            "random, or random-all. See --help for the full list."
        ) from ex


def pairing(arg):
    if compact(arg) == "random":
        return None, None
    # Try every boundary. Hyphenated names such as Young-Link remain valid.
    for at in re.finditer(r"(?i)\s+v(?:s\.?)?\s+|[-/,:+]|\s+", arg):
        a = compact(arg[: at.start()])
        b = compact(arg[at.end() :])
        if a in NAMES and b in NAMES:
            return NAMES[a], NAMES[b]
    raise argparse.ArgumentTypeError(
        "Specify two fighters, e.g. --matchup fox-marth, "
        "--p1 'Ice Climbers' --p2 Pikachu, or --matchup random"
    )


def resolve(pair, arena, seed):
    rng = random.Random(int(seed) ^ 0xA40E584C)
    chars = tuple(rng.choice(sorted(DISPLAY)) if c is None else c for c in pair)
    if arena == "random":
        arena = rng.choice(TOURNAMENT_STAGES)
    elif arena == "random-all":
        arena = rng.choice(VERSUS_STAGES)
    if arena is None:
        arena = "POKEMON_STADIUM" if set(chars) == {14, 25} else "FOUNTAIN_OF_DREAMS"
    return chars, arena


def costumes(chars):
    if len(chars) != 2:
        return (0,) * len(chars)
    if set(chars) == {2, 18}:
        return tuple({2: 2, 18: 4}[i] for i in chars)
    if set(chars) == {14, 25}:
        return tuple({14: 0, 25: 3}[i] for i in chars)
    return (0, int(chars[0] == chars[1]))


def label(chars):
    return "-".join(SHORT[i].lower().replace(" ", "_") for i in chars)


@functools.lru_cache(None)
def measurements(char):
    """Attack timings and reach from calibrate.py, indexed by simulation ID."""
    profile = json.loads((Path(__file__).parent / "timings.json").read_text())
    return profile[str(10 if char == 11 else int(char))]


@functools.lru_cache(None)
def attributes(char):
    """Physical properties generalize to other fighters and port orders."""
    p = measurements(char)
    a = p["attacks"]
    result = [p["squat"]]
    for name in ("nair", "fair", "bair", "uair", "dair", "grab", "ftilt", "fsmash"):
        result.extend((a[name]["first"], a[name]["reach"]))
    return tuple(result)


@functools.lru_cache(None)
def motion_labels(c):
    """Human-readable fallback for character-specific actions.
    Use the same state table as the installed simulator, independent of port.
    """
    folders = (
        "Mario Fox Captain Donkey Kirby Koopa Link Seak Ness Peach Popo Nana "
        "Pikachu Samus Yoshi Purin Mewtwo Luigi Mars Zelda CLink DrMario Falco "
        "Pichu GameWatch Ganon Emblem"
    ).split()
    if not 0 <= int(c) < len(folders):
        return {}
    folder = (
        Path(os.environ["TAS_SIM"]) / "src/melee/ft/chara" / ("ft" + folders[c])
    )
    labels = {}
    for file in folder.glob("*_Init.c"):
        for raw, number in re.findall(r"//\s*ft\w+?_MS_(\w+)\s*=\s*(\d+)", file.read_text()):
            state = int(number)
            if state < 341:
                continue
            short = raw.replace("SpecialAir", "Special")
            # Mr. Game & Watch uses character-specific states for some
            # ordinary attacks. The item on the sign also has its own ID.
            if c == 24 and re.fullmatch(r"SpecialS[1-9]", short):
                labels[state] = f"Judge {short[-1]}"
                continue
            family = re.match(r"Special(Hi|Lw|N|S)", short)
            if family:
                direction = family.group(1)
                simple = {"Hi": "up B", "Lw": "down B", "S": "side B", "N": "neutral B"}
                table = {
                    15: {"Hi": "Sing", "Lw": "Rest", "S": "Pound", "N": "Rollout"},
                    8: {"Hi": "PK Thunder", "S": "PK Fire", "N": "PK Flash", "Lw": "PSI Magnet"},
                    9: {"Hi": "Parasol", "S": "Peach Bomber", "Lw": "turnip"},
                    10: {"S": "Squall Hammer", "N": "Ice Shot", "Lw": "Blizzard", "Hi": "Belay"},
                    12: {"Hi": "Quick Attack", "Lw": "Thunder"},
                    23: {"Hi": "Agility", "Lw": "Thunder"},
                    24: {"Hi": "Fire", "N": "Chef", "Lw": "Oil Panic"},
                }
                labels[state] = table.get(c, {}).get(direction, simple[direction])
            else:
                common = {
                    "Attack11": "jab",
                    "Attack100Start": "rapid jab startup",
                    "Attack100Loop": "rapid jab",
                    "Attack100End": "rapid jab finish",
                    "AttackLw3": "dtilt",
                    "AttackS4": "fsmash",
                    "AttackAirN": "nair",
                    "AttackAirF": "fair",
                    "AttackAirB": "bair",
                    "AttackAirHi": "uair",
                    "AttackAirLw": "dair",
                    "LandingAirN": "nair landing",
                    "LandingAirB": "bair landing",
                    "LandingAirHi": "uair landing",
                }
                labels[state] = common.get(raw, re.sub(r"([a-z])([A-Z])", r"\1 \2", raw).lower())
    return labels
