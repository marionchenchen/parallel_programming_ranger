#!/usr/bin/env bash
# Lab setting: always use physical GPU 3 (see gpu.sh for the generic launcher).
export RANGER_GPU_INDEX=3
exec "$(cd "$(dirname "$0")" && pwd)/gpu.sh" "$@"
