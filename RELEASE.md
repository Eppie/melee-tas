# Components and limitations

The application searches both sides of a Versus singles match, exports a Slippi
replay and optionally verifies it with native playback. The Slipstream camera
and sound cues are specific to the example match.

| Component | Where to find it |
| --- | --- |
| Search, replay writer, tests and camera tools | [Melee TAS](README.md) |
| Gameplay, data extraction, checkpoints and replay hooks | [Simulator fork](https://github.com/Eppie/melee-brute/tree/tas), pinned in the [Makefile](Makefile) |
| Peppi | [Locked Python package](uv.lock), imported as `peppi_py`. Version 0.9.2 of `peppi-py-vladfi` supplies item and Stadium events. |
| Slippi Dolphin | External playback build. The optional camera links against local CMake objects. |

## Versus stages

All 29 Versus stages are selectable with the pinned simulator. The original
seeded `--stage random` draw still uses Battlefield, Final Destination,
Dream Land N64, Fountain of Dreams, Pokémon Stadium and Yoshi’s Story.
Use `--stage random-all` to include every stage.

On moving and split layouts the generator reads the current collision
floors near each fighter to choose destinations and plan recoveries.
Large gaps and long recoveries can stall searches with a narrow beam
or a small batch. Start with a preset budget such as `--budget fast`.

The [simulator checks](https://github.com/Eppie/melee-brute/tree/tas#what-the-stage-checks-cover)
cover stage behavior, checkpoints and restores. The integrated generator
also passed a Fox and Marth opening on every stage with seed 671513 and
Pokémon Stadium frozen. With resync disabled, Slippi Dolphin matched the
checked fighter states and 24,767 item updates across 12,296 frames.

Eleven longer input sequences exposed differences on Peach’s Castle,
Kongo Jungle, Brinstar, Rainbow Cruise, Green Greens, Fourside and Flat
Zone. After the fixes, the comparisons passed across all 42,155 frames
and 99,163 item updates.

The [seeded playback check](README.md#optional-native-playback-and-film)
rotates all 26 fighters through both ports on each full pass, with Stadium
transformations enabled. The following runs matched Slippi Dolphin with
resync disabled. The frame totals include the initial frame at -123 and
stop early if a player runs out of stocks.

| Seed | Stages | Stocks | Input limit | Frames compared | Item updates |
| --- | --- | ---: | ---: | ---: | ---: |
| 927401 | All 29 | 4 | 2,400 | 67,603 | 145,413 |
| 740239 | All 29 | 8 | 4,800 | 137,135 | 296,339 |
| 193847 | All 29 | 12 | 5,600 | 162,429 | 385,551 |
| 267537 | 3, 9, 11, 18 | 20 | 9,600 | 38,404 | 46,484 |

The [regression tests](tests/test_stages.py) also check when Kirby slides
off the Onett roof in Stone and when Young Link falls through a fading
Rainbow Cruise platform. Both transitions must repeat after rollback and
after restoring a save in a fresh match. These runs sample a subset of
fighter pairings and hazard sequences.

The comparison checks item timing, identity, owner, movement, state, damage
and timer. Slippi also records four item-specific bytes that can contain
unused memory or game addresses. The simulator preserves the tool variant
and the stage hazard’s attachment mode, and omits host addresses from
those fields. Use `--playback verify` for native metadata and an independent
check of a new export before sharing it.

## Raw replay fields

The [writer](replay/slp_writer.py) uses Slippi 3.18 post-frame data in
physical port order, including followers. Dolphin counts each character's
post updates on that port, including the countdown. The live and saved
writers use the same data.

The [stage check](tests/versus_playback.py) compares raw updates with
Dolphin and then checks every byte of each finished native post-frame
against the original recording. The raw comparison checks hit attribution,
ground and animation IDs, L-cancel results, combo counts, fractional action
frames, velocities, hitlag and instance IDs.

| Seed | Fighter updates | Held offscreen flags | Native object addresses | Native post-frame mismatches |
| --- | ---: | ---: | ---: | ---: |
| 927401 | 140,008 | 0 | 233 | 0 |
| 740239 | 283,872 | 0 | 265 | 0 |
| 193847 | 335,869 | 1 | 381 | 0 |

The offscreen flag comes from the preceding render. The simulator uses
the stage's camera mode and projects once per step. Dolphin can process
two inputs between renders. On Brinstar it kept Marth's previous screen
position for one extra frame. The check counts these one-frame delays
and fails on other visibility differences.

Slippi copies the entire action-specific word (`misc_as`) from the fighter.
It can hold a floating-point hitstun counter, an integer, two timers or
individual flags. The writer preserves those bits. A dynamic GameCube
object address has no equivalent in the simulator, so raw exports use
zero for that word. All such addresses in these runs came from Pikachu's
or Pichu's Thunder. Native exports preserve them.

## Playback and filming

The standard example runs with local disc data. Writing an SLP also requires
a compatible playback code list supplied locally. Native verification and
filming require a separate playback installation.

Local camera tests used [Ishiiruka](https://github.com/kyhavlov/Ishiiruka/tree/b8b6b9ba06eca3ddda82b9a9cd0d3fc5707ca03b)
with a local change to headless window handling. The camera depends on the
layout of that build. A clean build of the unmodified emulator still needs
testing. No emulator or game files are bundled here.

## Attribution

The simulator fork builds on [melee-brute](https://github.com/mateo19182/melee-brute),
[melee-sim-light](https://github.com/kyhavlov/melee-sim-light) and
[doldecomp/melee](https://github.com/doldecomp/melee). The simulator's
[contributing guide](https://github.com/Eppie/melee-brute/blob/tas/CONTRIBUTING.md#source-and-documentation-ownership)
records its unresolved licensing status. The replay writer began as a local
addition to [Slippi AI](https://github.com/vladfi1/slippi-ai). Its
[MIT notice](replay/LICENSE.slippi-ai) is retained. This project does not
add a repository-wide license.
