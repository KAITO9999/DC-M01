#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build
command -v glslangValidator >/dev/null || { echo "missing glslangValidator" >&2; exit 2; }
command -v clang++ >/dev/null || { echo "missing clang++" >&2; exit 2; }
test -f "$PREFIX/include/vulkan/vulkan.h" || { echo "missing Vulkan headers; install the Termux vulkan-headers package" >&2; exit 2; }
glslangValidator -V native/gru_batch.comp -o build/gru_batch.spv
clang++ -std=c++17 -O2 -Wall -Wextra -Wno-missing-field-initializers native/vulkan_gru_batch_infer.cpp -o build/vulkan_gru_batch_infer -lvulkan
echo "Built batched Vulkan GRU inference backend."
