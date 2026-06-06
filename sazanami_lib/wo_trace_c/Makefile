# Build the flat-ABI WO-frame trace core.
# Produces wo_trace_core.so, loaded by wo_trace_c.py via ctypes.
# Links GSL (gsl_odeiv2) for the GLoW-faithful adaptive
# error-controlled contour ODE integrator (minimum path).
#
#   make            # build wo_trace_core.so
#   make clean
#
# GSL paths default to the active conda env via CONDA_PREFIX (override on the cmd
# line: make GSL_INC=... GSL_LIBDIR=...).

UNAME_S    := $(shell uname -s)
CC         ?= cc
GSL_INC    ?= $(CONDA_PREFIX)/include
GSL_LIBDIR ?= $(CONDA_PREFIX)/lib
CFLAGS     ?= -O3 -ffast-math -fPIC -Wall -Wextra -I$(GSL_INC)
LDFLAGS    ?= -L$(GSL_LIBDIR) -lgsl -lgslcblas -lm

ifeq ($(UNAME_S),Darwin)
SHLIB_FLAGS = -dynamiclib
TARGET      = wo_trace_core.so
else
SHLIB_FLAGS = -shared
TARGET      = wo_trace_core.so
endif

all: $(TARGET)

$(TARGET): wo_trace_core.c
	$(CC) $(CFLAGS) $(SHLIB_FLAGS) -o $(TARGET) wo_trace_core.c $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
