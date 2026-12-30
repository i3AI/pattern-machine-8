#!/bin/sh
set -eu
cd "$(dirname "$0")"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared ../../pm8/parts.cpp -o parts.so
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -fPIC -shared -DWHOLE_REPLAY ../../pm8/parts.cpp -o whole.so
