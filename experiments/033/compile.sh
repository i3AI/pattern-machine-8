#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared ../../pm8/modulation.cpp -o modulation.so
