# Melee TAS

Generate tool-assisted Versus singles matches from controller inputs and save
Slippi replays. Both players search for attacks, escapes and recoveries. A local
simulator evaluates both controllers. The camera and Dolphin playback tools
are optional.

Choose any of the 26 fighters and [29 Versus stages](RELEASE.md#versus-stages).
The generator accepts stage names and Slippi IDs.

[The simulator fork](https://github.com/Eppie/melee-brute/tree/tas) provides
the gameplay code, checkpoints and replay hooks. Setup downloads the tested
revision. See [components and limitations](RELEASE.md) for details.

## Try Slipstream

Fox commits to a back air on frame 457. Three frames later, Falcon’s knee and
the back air connect together. Falcon techs under the Flyer on 488 and Fox
loses the first stock on 533. The [example](examples/slipstream/demo.py)
uses a 21 KiB controller tape so you can reproduce the exchange without a
search, video, game recording or trained model.

Use Linux x86-64 or macOS on Apple Silicon with Git, GNU Make, uv and
Python 3.12. The simulator needs Clang with lld and llvm-profdata from the
same LLVM release, and the search engine needs GCC with OpenMP. Any recent
versions work; the build finds them on `PATH`.

- **Linux**: install binutils and a Clang, lld and LLVM toolchain, such as
  Ubuntu's `clang-20`, `lld-20` and `llvm-20`, plus GCC. Use a case-sensitive
  filesystem.
- **macOS**: install the Xcode command line tools, then
  `brew install llvm lld gcc uv`. Game data extraction runs the PowerPC
  compiler in a Linux container, so it also needs a running Docker engine
  such as [Colima](https://github.com/abiosoft/colima).

Use paths without spaces for the source trees. The simulator extracts game
data locally from your own NTSC 1.02 disc image.

```sh
git clone https://github.com/Eppie/melee-tas.git
cd melee-tas
export TAS_ISO=/absolute/path/to/your/SSBM.iso
make setup
./tas test -v
./tas demo
```

The demo checks actions, positions, damage and stocks for both fighters on all
668 controller frames. The replay also has an initial reset frame.

Run `make test` to build and check the roster, replay tools and stage selection
without a disc image. After setup it also tests openings and rollback on every
stage. Set `TAS_CODES` to include replay export in that check.

Setup keeps the pinned source and extracted game data in the ignored `simulator/`
directory. To use an existing compatible simulator checkout, export `TAS_SIM`
with its absolute path before building. Use `make build` if that checkout
already has the current extracted data. The build remembers the simulator
directory under `.local/`.

When upgrading from an older pin, move the old `simulator/` directory aside
and rerun `make setup`. This preserves any local changes in the old checkout.

## Simulator builds

`make setup` and `make build` use Clang by default: the newest one on `PATH`,
or Homebrew's `llvm` on macOS. Set `FAST_CLANG` to pick another, and `CC` to
pick the GCC for the search engine. With game data available,
the first build trains a compiler profile on controller inputs for all 29
stages and enables ThinLTO. Later builds reuse the profile until the trainer
or inputs change. Before extraction, `make test` builds with Clang and skips
profile training. Running `make setup` afterward enables the optimized build.

For a comparison with GCC, select it for both the build and the launcher.

```sh
make TAS_FAST=0 build
TAS_FAST=0 ./tas test -v
```

Each build has its own simulator, search engine and probes. Omit `TAS_FAST`
to return to Clang. Existing `make fast` and `TAS_FAST=1` commands also use
Clang. The `--budget` option controls the amount of search work independently
of the build.

## Export and generate

Set `TAS_CODES` to a local, uncompressed Slippi 3.18 replay carrying the standard
frozen Stadium code list, or to the corresponding raw list. The writer reads
the split list from the replay header, checks its digest and uses only those codes.
The [reader](replay/codes.py) rejects a different list. Transforming Stadium
removes its freeze block during export.

```sh
export TAS_CODES=/absolute/path/to/a/compatible.slp
./tas demo --out Slipstream.slp
./tas generate --matchup falcon-fox --stage bigblue --seed 322776 --budget fast
./tas generate --matchup fox-marth --stage "Poké Floats" --budget fast
./tas generate --matchup random --stage random-all --budget fast
```

The demo reproduces the selected opening stock. Generating a match with the
same seed runs a fresh four-stock search. Use `--stage random` for the original
six tournament stages or `--stage random-all` for all 29. Run
`./tas generate --help` for the names and IDs. For example, `--stage 23`
also selects Poké Floats.

The generator writes the replay, inputs and diagnostics to a new directory
under `showmatch/runs/`. Use `--out` to select a different directory.

## Optional native playback and film

The simulator records ground IDs, L-cancel results, combo counts, hit
attribution, animation and instance IDs, fractional counters, fighter
state flags and the action-specific word. It tracks character usage through
transformations and includes active Ice Climbers followers.

`./tas generate` uses the native Slippi recording when you run the viewer or
set both `TAS_DOLPHIN` and `TAS_ISO`. This preserves the actual render timing
and GameCube object addresses in the finished replay. Otherwise it exports
directly from the simulator.

- `--playback raw` always uses the simulator. It projects visibility once per
  step and writes zero for dynamic GameCube addresses.
- `--playback native` selects the Dolphin recording explicitly.
- `--playback verify` also checks playback with resync off and on.

Headless playback requires a compatible Slippi playback build, `xvfb-run`
on Linux, and the configured disc image.

```sh
export TAS_ISHIIRUKA=/absolute/path/to/built/Ishiiruka
export TAS_DOLPHIN="$TAS_ISHIIRUKA/build/Binaries/dolphin-emu-nogui"
./tas demo --verify --out native.slp
./tas generate --matchup falcon-fox --stage bigblue --budget fast --playback verify
```

Verification regenerates the native file with resync disabled, checks controller
inputs and recorded states, then replays with resync both disabled and enabled.
You can compare an export to an earlier native recording with
`./tas demo --compare /path/to/Slipstream.slp`.

To compare the simulator with Dolphin on all 29 stages, use the same
playback setup and `TAS_CODES`. Each run needs a new output directory.

```sh
./tas check-stages output/short --jobs 4
./tas check-stages output/long --seed 740239 --frames 4800 --stocks 8 --jobs 4
```

Each pass shuffles the roster and plays a seeded sequence of controller
inputs with resync disabled. Add `--stages 9 11` to either command to run
only Onett and Rainbow Cruise with the same matchups and inputs. Each stage
gets its own directory with the replays and a playback log. The check
reports held visibility flags and native object addresses, then compares
every saved native post-frame byte with the recording. It exits with an
error if any comparison fails. See the
[coverage and limitations](RELEASE.md#versus-stages).

The Slipstream camera and the live viewer run on Linux only. They also need
local Ishiiruka CMake objects for its `dolphin-nogui` target, software OpenGL,
FFmpeg, a C++17 compiler and libpng headers. The camera builder links a separate
executable from those objects. It leaves the emulator checkout alone.

```sh
make film
bash examples/slipstream/render.sh preview
```

The preview renders 1,055 frames and a synchronized stereo mix. Use `full` for
the eleven-pass 1080p cut and allow about 60 GB for intermediate frames.
Each run creates a separate directory under `output/`. The shot list and
sound cues in this example are specific to the opening stock.
