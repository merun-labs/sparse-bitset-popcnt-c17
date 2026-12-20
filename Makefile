CC ?= gcc
CFLAGS_TU1 = -O2 -std=c17 -Wall -Wextra -Werror
CFLAGS_TU2 = -O2 -std=c17 -Wall -Wextra -Werror -mavx2 -mpopcnt
CFLAGS_BENCH = -O2 -std=c17 -Wall -Wextra -Werror

all: bitset_bench

bitset_tu1_portable.o: bitset_tu1_portable.c bitset_popcnt.h
	$(CC) $(CFLAGS_TU1) -c bitset_tu1_portable.c -o bitset_tu1_portable.o

bitset_tu2_avx2.o: bitset_tu2_avx2.c bitset_popcnt.h
	$(CC) $(CFLAGS_TU2) -c bitset_tu2_avx2.c -o bitset_tu2_avx2.o

bitset_bench.o: bitset_bench.c bitset_popcnt.h
	$(CC) $(CFLAGS_BENCH) -c bitset_bench.c -o bitset_bench.o

bitset_bench: bitset_tu1_portable.o bitset_tu2_avx2.o bitset_bench.o
	$(CC) bitset_tu1_portable.o bitset_tu2_avx2.o bitset_bench.o -o bitset_bench

run: bitset_bench
	./bitset_bench

clean:
	rm -f bitset_tu1_portable.o bitset_tu2_avx2.o bitset_bench.o bitset_bench

.PHONY: all run clean
