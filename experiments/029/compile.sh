#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared ../../pm8/fusion.cpp -o fusion.so
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared -DRECOMBINE ../../pm8/fusion.cpp -o recombine.so
