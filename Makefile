export TAS_SIM ?= $(if $(wildcard .local/simulator),$(file <.local/simulator),$(CURDIR)/simulator)
export TAS_SIM := $(abspath $(TAS_SIM))
export TAS_FAST ?= 1
export PY := $(CURDIR)/.venv/bin/python
JOBS ?= 8
SIM_URL := https://github.com/Eppie/melee-brute.git
SIM_REV := 07e0ccdeae813b5bb0b6456700f52813a499a41b
.DEFAULT_GOAL := build

ifneq ($(TAS_FAST),1)
ifneq ($(TAS_FAST),0)
$(error TAS_FAST must be 1 (Clang) or 0 (GCC))
endif
endif

SIM_MAKE = $(MAKE) -C "$(TAS_SIM)" -j$(JOBS)
# Toolchains are found, not pinned: the simulator's script picks the newest
# Clang with its lld and llvm-profdata, and tools/find_gcc.sh picks a GCC
# with OpenMP. Set FAST_CLANG or CC to choose one.
TAS_CLANG = $(or $(FAST_CLANG),$(shell "$(TAS_SIM)/tools/build/llvm_toolchain.sh" clang))
TAS_GCC = $(if $(filter default,$(origin CC)),$(shell "$(CURDIR)/tools/find_gcc.sh"),$(CC))

.PHONY: build fast check-simulator setup test film
check-simulator:
	@if [ "$(TAS_SIM)" = "$(CURDIR)/simulator" ]; then \
		set -eu; \
		if [ ! -e "$(TAS_SIM)" ]; then \
			mkdir -p .local; \
			tmp=$$(mktemp -d .local/sim.XXXXXXXX); \
			git init -q "$$tmp"; \
			git -C "$$tmp" remote add origin "$(SIM_URL)"; \
			git -C "$$tmp" fetch --quiet --depth=1 --no-tags origin "$(SIM_REV)"; \
			GIT_LFS_SKIP_SMUDGE=1 git -C "$$tmp" checkout -q --detach "$(SIM_REV)"; \
			mv "$$tmp" "$(TAS_SIM)"; \
		fi; \
		test "$$(git -C "$(TAS_SIM)" rev-parse HEAD)" = "$(SIM_REV)" || \
			{ echo "Move the existing simulator directory aside or set TAS_SIM to another checkout." >&2; exit 1; }; \
	fi
	@test -f "$(TAS_SIM)/src/melee/gr/grcorneria.c" && grep -q KONGO_JUNGLE_N64 "$(TAS_SIM)/melee_sim/config.py" || \
		(echo "Set TAS_SIM to the TAS simulator with all 29 Versus stages. See README.md." >&2; exit 1)

fast:
	$(MAKE) TAS_FAST=1 build

build setup: check-simulator
	uv sync --locked --python 3.12 --inexact
	@if [ "$@" = setup ]; then \
		test -n "$(TAS_ISO)" || { echo "Set TAS_ISO to the path of your NTSC 1.02 ISO." >&2; exit 1; }; \
		$(MAKE) -C "$(TAS_SIM)" extract ISO="$(TAS_ISO)"; \
	fi
ifeq ($(TAS_FAST),1)
	@if test -f "$(or $(MSL_DATA_DIR),$(TAS_SIM)/data)/raw/manifest.json"; then \
		$(SIM_MAKE) python-fast; \
	else \
		echo "No game data yet. Building Clang without profile training."; \
		$(SIM_MAKE) HOST_CC="$(TAS_CLANG)" BUILD_ROOT="$(TAS_SIM)/build/melee_core/fast" python-release; \
	fi
else
	$(SIM_MAKE) HOST_CC="$(TAS_GCC)" BUILD_ROOT="$(TAS_SIM)/build/melee_core/gnu" python-release
endif
	$(MAKE) -C showmatch all CC="$(TAS_GCC)" CLANG="$(TAS_CLANG)"
	@mkdir -p .local
	@printf '%s\n' "$(TAS_SIM)" > .local/simulator

test: build
	./tas test -v

film:
	uv sync --locked --group film
	$(PY) viewer/camera_build.py --film .local/film
