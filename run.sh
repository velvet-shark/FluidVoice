#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
build="$(mktemp -d)"
trap 'rm -f "$build/probe"; rmdir "$build"' EXIT
xcrun swiftc -O -warnings-as-errors CohereSurfaceProbe.swift -o "$build/probe"
sw_vers
sysctl -n machdep.cpu.brand_string
for steps in 120 240; do
    for mode in gpu cpu gpu cpu; do
        echo "Test $mode $steps"
        "$build/probe" "$mode" "$steps" "$@"
        echo "after process exit $(/usr/sbin/ioclasscount IOSurface)"
    done
done
