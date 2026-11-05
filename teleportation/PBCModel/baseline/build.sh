#!/bin/bash
# Build the PBCModel baseline binary: the pristine RESCQ simulator with
# EXACTLY one behavioural change (the Clifford correction, external
# review finding 3) plus one opt-in option, realised as three
# shadow-patched translation units:
#   Gate.cpp, BaseStarArchitecture.cpp  the Clifford correction;
#   main.cpp                            the config key extra_ancilla = k
#                                       (default 0): the grid is sized for
#                                       n + k data positions, the k extra
#                                       ones gate-less (dead) like RESCQ's
#                                       rounding positions; k = 0 (or the
#                                       key absent) is RESCQ's own sizing;
#                                       and the config key first_seed = s
#                                       (default 0, added 2026-10-28): runs
#                                       use seeds s .. s + number_of_runs - 1.
# Each binary is linked to <name>.new and renamed into place: an atomic
# replace, so processes already running keep the old file and no process
# ever executes a file overwritten in place (macOS can hang on that).
# Every other translation unit is LINKED FROM THE ORIGINAL PREBUILT
# OBJECTS in RESCQ/build, so the unchanged code is bit-identical by
# construction. RESCQ/ itself is never modified.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RESCQ="$HERE/../../../RESCQ"
CXX=/Library/Developer/CommandLineTools/usr/bin/c++
FLAGS="-I/opt/homebrew/include -nostdinc++ -isystem /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include/c++/v1 -O3 -DNDEBUG -std=gnu++17 -arch arm64 -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.2.sdk -Wall -Wextra -pedantic -Ofast -g"
mkdir -p "$HERE/obj"
$CXX $FLAGS -I"$RESCQ/simulator" -c "$HERE/Gate.cpp" -o "$HERE/obj/Gate.o"
$CXX $FLAGS -I"$RESCQ/simulator" -c "$HERE/BaseStarArchitecture.cpp" -o "$HERE/obj/BaseStarArchitecture.o"
$CXX $FLAGS -I"$RESCQ/simulator" -c "$HERE/main.cpp" -o "$HERE/obj/main.o"
O="$RESCQ/build/simulator/CMakeFiles"
$CXX -arch arm64 -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.2.sdk \
    "$HERE/obj/main.o" \
    "$O/Config.dir/Config.cpp.o" \
    "$O/LogicalQubit.dir/LogicalQubit.cpp.o" \
    "$O/StaticStarArchitecture.dir/StaticStarArchitecture.cpp.o" \
    "$O/AutoBraidStarArchitecture.dir/AutoBraidStarArchitecture.cpp.o" \
    "$O/DynamicStarArchitecture.dir/DynamicStarArchitecture.cpp.o" \
    "$HERE/obj/Gate.o" "$HERE/obj/BaseStarArchitecture.o" \
    -o "$HERE/sim.new"
mv -f "$HERE/sim.new" "$HERE/sim"
echo "built $HERE/sim"

# pristine-rebuild: the UNMODIFIED RESCQ sources for the two shadowed
# TUs, compiled with today's toolchain and linked identically -- the
# discriminator between patch effects and compiler-vintage FP drift
$CXX $FLAGS -I"$RESCQ/simulator" -c "$RESCQ/simulator/Gate.cpp" -o "$HERE/obj/Gate_pristine.o"
$CXX $FLAGS -I"$RESCQ/simulator" -c "$RESCQ/simulator/BaseStarArchitecture.cpp" -o "$HERE/obj/Base_pristine.o"
$CXX -arch arm64 -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.2.sdk \
    "$RESCQ/build/CMakeFiles/sim.dir/simulator/main.cpp.o" \
    "$O/Config.dir/Config.cpp.o" \
    "$O/LogicalQubit.dir/LogicalQubit.cpp.o" \
    "$O/StaticStarArchitecture.dir/StaticStarArchitecture.cpp.o" \
    "$O/AutoBraidStarArchitecture.dir/AutoBraidStarArchitecture.cpp.o" \
    "$O/DynamicStarArchitecture.dir/DynamicStarArchitecture.cpp.o" \
    "$HERE/obj/Gate_pristine.o" "$HERE/obj/Base_pristine.o" \
    -o "$HERE/sim_pristine_rebuild.new"
mv -f "$HERE/sim_pristine_rebuild.new" "$HERE/sim_pristine_rebuild"
echo "built $HERE/sim_pristine_rebuild"
