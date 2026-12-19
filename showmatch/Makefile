SIM := $(abspath $(TAS_SIM))
LIB = $(abspath $(SIM)/build/melee_core/python-release)
CFLAGS = -std=c11 -march=native -fopenmp -fPIC -O3 -Wall -Wextra -Werror -fno-strict-aliasing
engine.so: Makefile engine.c $(wildcard *.h) $(SIM)/src/api.h $(LIB)/libmelee_core.so
	$(CC) $(CFLAGS) -shared -I$(SIM)/src engine.c -L$(LIB) -Wl,-rpath,$(LIB) -lmelee_core -lm -o $@.$$$$ && mv $@.$$$$ $@

# The optional probe reads internal fields, so compile against the flags
# and layout of this exact simulator. A second process may build the same
# probe at the same time. Publish a complete image with a single rename.
PROBE_SRC = capsules.c $(SIM)/src/sysdolphin/baselib/mtx.c $(SIM)/src/platform/dolphin_mtx.c \
             $(SIM)/src/runtime/ppc_sqrt.c $(SIM)/src/runtime/math.c
PROBE_INCLUDE = $(SIM)/src/api.c $(SIM)/src/runtime/batch.c $(SIM)/src/melee/lb/lbcollision.c \
                $(shell find $(SIM)/src -name '*.h')
ifneq (,$(filter %tas-probes.so,$(MAKECMDGOALS)))
tas-probes.so: $(LIB)/libmelee_core.so $(LIB)/compile-flags.stamp
tas-probes.so: $(PROBE_SRC) $(PROBE_INCLUDE) support.h Makefile
	clang-20 $$(cut -d '|' -f1 $(filter %compile-flags.stamp,$^)) -std=gnu11 \
		-ffunction-sections -fdata-sections -Wl,--gc-sections -Wl,-z,defs -fvisibility=hidden \
		-ffp-contract=off -O3 -march=native -UMSL_CORE_SHARED -w -fPIC -shared \
		-o $@.$$$$ $(PROBE_SRC) -lm && mv $@.$$$$ $@
endif
