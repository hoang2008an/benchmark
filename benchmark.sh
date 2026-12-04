#!/bin/bash

# benchmark.sh - Script to build and run benchmark_full with configurable parameters
# Usage: ./benchmark.sh [MIN_SIZE] [MAX_SIZE] [MULTIPLIER] [BENCHMARK_OPTIONS]

set -e

# Default values
MIN_SIZE=${1:-64}
MAX_SIZE=${2:-2048}
MULTIPLIER=${3:-2}
BENCHMARK_OPTIONS="${@:4}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Matrix Multiplication Benchmark Script ===${NC}"
echo -e "${YELLOW}Configuration:${NC}"
echo -e "  Min Size: ${GREEN}${MIN_SIZE}${NC}"
echo -e "  Max Size: ${GREEN}${MAX_SIZE}${NC}"
echo -e "  Multiplier: ${GREEN}${MULTIPLIER}${NC}"
echo -e "  Additional Options: ${GREEN}${BENCHMARK_OPTIONS}${NC}"
echo

# Create build directory if it doesn't exist
if [ ! -d "build" ]; then
    echo -e "${BLUE}Creating build directory...${NC}"
    mkdir -p build
fi

cd build

# Configure with CMake
echo -e "${BLUE}Configuring with CMake...${NC}"
cmake ..  \
  -DBENCHMARK_MIN_SIZE=${MIN_SIZE} \
  -DBENCHMARK_MAX_SIZE=${MAX_SIZE} \
  -DBENCHMARK_MULTIPLIER=${MULTIPLIER}

# Build
echo -e "${BLUE}Building benchmark_full...${NC}"
make -j$(nproc) benchmark_full

# Check if build was successful
if [ ! -f "benchmark_full" ]; then
    echo -e "${RED}Error: benchmark_full executable not found!${NC}"
    exit 1
fi

echo -e "${GREEN}Build successful!${NC}"
echo

# Show available tests
echo -e "${BLUE}Available benchmark tests:${NC}"
./benchmark_full --benchmark_list_tests

echo
echo -e "${BLUE}Running benchmark_full...${NC}"
echo -e "${YELLOW}Command: ./benchmark_full ${BENCHMARK_OPTIONS}${NC}"
echo

# Run the benchmark
./benchmark_full ${BENCHMARK_OPTIONS}

echo
echo -e "${GREEN}Benchmark completed!${NC}"