export TAS_SIM ?= $(if $(wildcard .local/simulator),$(file <.local/simulator),$(CURDIR)/simulator)
export TAS_SIM := $(abspath $(TAS_SIM))
export PY := $(CURDIR)/.venv/bin/python
JOBS ?= 8
SIM_URL := https://github.com/Eppie/melee-brute.git
SIM_REV := 3ca199d05902adf392aba767f130324e10840ced
.DEFAULT_GOAL := build

.PHONY: build check-simulator setup test film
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

build: check-simulator
	uv sync --locked --python 3.12 --inexact
	$(MAKE) -C "$(TAS_SIM)" -j$(JOBS) python-release
	$(MAKE) -C showmatch engine.so tas-probes.so
	@mkdir -p .local
	@printf '%s\n' "$(TAS_SIM)" > .local/simulator

setup: build
	@test -n "$(TAS_ISO)" || (echo "Set TAS_ISO to the path of your NTSC 1.02 ISO." >&2; exit 1)
	$(MAKE) -C "$(TAS_SIM)" extract ISO="$(TAS_ISO)"

test: build
	./tas test -v

film:
	uv sync --locked --group film
	$(PY) viewer/camera_build.py --film .local/film
