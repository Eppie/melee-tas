export TAS_SIM ?= $(if $(wildcard .local/simulator),$(file <.local/simulator),$(CURDIR)/simulator)
export TAS_SIM := $(abspath $(TAS_SIM))
export TAS_FAST ?= 1
export PY := $(CURDIR)/.venv/bin/python
JOBS ?= 8
SIM_URL := https://github.com/Eppie/melee-brute.git
SIM_REV := 3947ea2a2256d7fe020ed16f592763f57ec5b243
.DEFAULT_GOAL := build

ifneq ($(TAS_FAST),1)
ifneq ($(TAS_FAST),0)
$(error TAS_FAST must be 1 (Clang) or 0 (GCC))
endif
endif

SIM_MAKE = $(MAKE) -C "$(TAS_SIM)" -j$(JOBS)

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
			mv -T "$$tmp" "$(TAS_SIM)"; \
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
		$(SIM_MAKE) HOST_CC=clang-20 BUILD_ROOT="$(TAS_SIM)/build/melee_core/fast" python-release; \
	fi
else
	$(SIM_MAKE) HOST_CC=gcc BUILD_ROOT="$(TAS_SIM)/build/melee_core/gnu" python-release
endif
	$(MAKE) -C showmatch all
	@mkdir -p .local
	@printf '%s\n' "$(TAS_SIM)" > .local/simulator

test: build
	./tas test -v

film:
	uv sync --locked --group film
	$(PY) viewer/camera_build.py --film .local/film
