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

The generator supports Battlefield, Final Destination, Dream Land N64,
Fountain of Dreams, Pokémon Stadium, Yoshi’s Story and Big Blue. Seeded
random selection draws from the first six. Use `--stage bigblue` to select
Big Blue explicitly.

The [experimental branch](https://github.com/Eppie/melee-brute/tree/versus-stages)
has implementations for all 29 stages. Its Big Blue code and data loader
differ from the pinned version. Keep this branch in a separate checkout
while testing.

All 29 stages passed the simulator’s [stage checks](https://github.com/Eppie/melee-brute/tree/versus-stages#what-the-stage-checks-cover),
including 28,680 randomized steps per stage with repeated copies and
restores. In a separate two-seed Fox and Marth comparison, the tested
fighter, item and random state matched Slippi Dolphin on every stage.

Before enabling the additional stages here, reconcile the simulator versions
and check targeting, recovery and replay export in the generator. The seeded
six-stage draw stays unchanged.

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
