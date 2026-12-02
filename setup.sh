#!/bin/bash

# Create third_party directory if it doesn't exist
mkdir -p third_party

# Check if benchmark is already downloaded
if [ ! -d "third_party/benchmark" ]; then
    echo "Downloading Google Benchmark..."
    cd third_party
    git clone https://github.com/google/benchmark.git
    cd benchmark
    git checkout v1.8.3
    cmake -E make_directory "build"
    cmake -E chdir "build" cmake -DBENCHMARK_ENABLE_TESTING=OFF -DCMAKE_BUILD_TYPE=Release ..
    cmake --build "build" --config Release
    cd ../..
else
    echo "Google Benchmark already downloaded"
fi

# Check if pybind11 is already downloaded
if [ ! -d "third_party/pybind11" ]; then
    echo "Downloading pybind11..."
    cd third_party
    git clone https://github.com/pybind/pybind11.git
    cd pybind11
    git checkout v3.0.0
    cmake -E make_directory "build"
    cmake -E chdir "build" cmake -DPYBIND11_TEST=OFF -DCMAKE_BUILD_TYPE=Release ..
    cmake --build "build" --config Release
    cd ../..
else
    echo "pybind11 already downloaded"
fi

# Install Python dependencies
echo "Installing Python dependencies..."
uv  pip install -r requirements.txt