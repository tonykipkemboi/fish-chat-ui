#!/usr/bin/env bash
set -euo pipefail
src=${LLAMA_SOURCE:-"$HOME/src/llama.cpp"}
g++ -std=c++17 -O3 -fPIC -shared -I"$src/include" -I"$src/ggml/include" bridge.cpp -L./lib -Wl,-rpath,'$ORIGIN' -lllama -o lib/bridge.new.so
mv lib/bridge.new.so lib/bridge.so
