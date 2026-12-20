SIM := $(abspath $(TAS_SIM))
TAS_FAST ?= 1
CORE := $(SIM)/build/melee_core/$(if $(filter 1,$(TAS_FAST)),fast,gnu)
OUT := $(CORE)/melee-tas/
LIB := $(CORE)/python-release
# The engine needs OpenMP; the probes need the Clang that built the library.
ifeq ($(origin CC),default)
CC := $(shell ../tools/find_gcc.sh)
endif
CLANG ?= $(shell "$(SIM)/tools/build/llvm_toolchain.sh" clang)
ifeq ($(shell uname -s),Darwin)
PROBE_LINK_FLAGS := -Wl,-dead_strip
else
PROBE_LINK_FLAGS := -Wl,--gc-sections -Wl,-z,defs
endif
.PHONY: all
all: $(OUT)engine.so $(OUT)tas-probes.so

CFLAGS = -std=c11 -march=native -fopenmp -fPIC -O3 -Wall -Wextra -Werror -fno-strict-aliasing
$(OUT)engine.so: Makefile engine.c $(wildcard *.h) $(SIM)/src/api.h $(LIB)/libmelee_core.so
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -shared -I$(SIM)/src engine.c -L$(LIB) -Wl,-rpath,$(LIB) -lmelee_core -lm -o $@.$$$$ && mv $@.$$$$ $@

# The optional probe reads internal fields, so compile against the flags
# and layout of this exact simulator. A second process may build the same
# probe at the same time. Publish a complete image with a single rename.
PROBE_SRC = capsules.c $(SIM)/src/sysdolphin/baselib/mtx.c $(SIM)/src/platform/dolphin_mtx.c \
             $(SIM)/src/runtime/ppc_sqrt.c $(SIM)/src/runtime/math.c
PROBE_INCLUDE = $(SIM)/src/api.c $(SIM)/src/runtime/batch.c $(SIM)/src/melee/lb/lbcollision.c \
                $(shell find $(SIM)/src -name '*.h')
$(OUT)tas-probes.so: $(LIB)/libmelee_core.so $(LIB)/compile-flags.stamp
$(OUT)tas-probes.so: $(PROBE_SRC) $(PROBE_INCLUDE) support.h Makefile
	@mkdir -p $(@D)
	"$(CLANG)" $$(cut -d '|' -f1 $(filter %compile-flags.stamp,$^)) -std=gnu11 \
		-ffunction-sections -fdata-sections $(PROBE_LINK_FLAGS) -fvisibility=hidden \
		-ffp-contract=off -O3 -march=native -UMSL_CORE_SHARED -w -fPIC -shared \
		-o $@.$$$$ $(PROBE_SRC) -lm && mv $@.$$$$ $@
