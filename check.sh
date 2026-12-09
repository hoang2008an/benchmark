#!/bin/bash

# check.sh - Script to build and run check_matmul (correctness vs numpy)
# Usage: ./check.sh [M] [K] [N]
#        ./check.sh sweep        # chay nhieu size, ke ca size le / khong chia het block

set -e

# Default values
MODE="single"
if [ "$1" = "sweep" ]; then
    MODE="sweep"
    M=512; K=512; N=512
else
    M=${1:-512}
    K=${2:-512}
    N=${3:-512}
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Matrix Multiplication Check Script ===${NC}"
echo -e "${YELLOW}Configuration:${NC}"
echo -e "  Mode: ${GREEN}${MODE}${NC}"
if [ "$MODE" = "single" ]; then
    echo -e "  M, K, N: ${GREEN}${M} ${K} ${N}${NC}"
fi
echo

# Create build directory if it doesn't exist
if [ ! -d "build" ]; then
    echo -e "${BLUE}Creating build directory...${NC}"
    mkdir -p build
fi

cd build

# Configure with CMake (pybind11 lay tu pip)
echo -e "${BLUE}Configuring with CMake...${NC}"
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$(python -m pybind11 --cmakedir)"

# Build
echo -e "${BLUE}Building check_matmul...${NC}"
make -j$(nproc) check_matmul

# Find executable (Linux/WSL: ./check_matmul, MSVC: ./Release/check_matmul.exe)
EXE=""
for p in ./check_matmul ./check_matmul.exe ./Release/check_matmul.exe; do
    if [ -f "$p" ]; then EXE="$p"; break; fi
done

if [ -z "$EXE" ]; then
    echo -e "${RED}Error: check_matmul executable not found!${NC}"
    exit 1
fi

echo -e "${GREEN}Build successful!${NC}"
echo

run_one() {
    echo -e "${YELLOW}Command: ${EXE} $1 $2 $3${NC}"
    "$EXE" "$1" "$2" "$3"
}

if [ "$MODE" = "single" ]; then
    echo -e "${BLUE}Running check_matmul...${NC}"
    if run_one "$M" "$K" "$N"; then
        echo
        echo -e "${GREEN}Check PASSED!${NC}"
    else
        echo
        echo -e "${RED}Check FAILED!${NC}"
        exit 1
    fi
else
    echo -e "${BLUE}Running sweep...${NC}"
    SIZES=(
        "1 1 1" "1 5 1" "5 1 5" "2 3 4" "7 7 7" "8 8 8" "16 16 16"
        "31 33 35" "33 17 65" "64 64 64" "127 129 131"
        "1 256 256" "256 256 1" "256 1 256"
        "256 256 256" "512 512 512" "500 300 700"
    )
    FAILED=0
    set +e
    for s in "${SIZES[@]}"; do
        echo
        run_one $s
        if [ $? -ne 0 ]; then FAILED=$((FAILED + 1)); fi
    done
    set -e
    echo
    if [ $FAILED -eq 0 ]; then
        echo -e "${GREEN}All ${#SIZES[@]} sizes PASSED!${NC}"
    else
        echo -e "${RED}${FAILED}/${#SIZES[@]} sizes FAILED!${NC}"
        exit 1
    fi
fi