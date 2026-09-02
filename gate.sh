#!/usr/bin/env bash
# The quality gate — fmt, clippy, tests — ordered cheapest-fail-first.
# POSIX/Linux/macOS twin of gate.ps1 (same phases, same order, same rationale).
#
#   ./gate.sh                 full gate (needs a wgpu adapter for the GPU suites)
#   ./gate.sh --skip-tests    fmt + clippy only (seconds-scale pre-commit check)
#   ./gate.sh --no-gpu        full CPU gate on a box with no GPU adapter: skips
#                             the GPU-gated crates (galaxy-gpu, galaxy-render)
#                             and xtask's GPU test binaries, which fail LOUD by
#                             design when no adapter is present (DESIGN M3/M4).
#
# `--no-gpu` is a reduced gate, not a substitute: the GPU suites (LBVH stages,
# resident stepper, render invariants, GPU SPH) are only proven on a GPU box.
set -u
cd "$(dirname "$0")"
SKIP_TESTS=0
NO_GPU=0
for arg in "$@"; do
  case "$arg" in
    --skip-tests) SKIP_TESTS=1 ;;
    --no-gpu) NO_GPU=1 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

t0=$(date +%s)
phase() {
  local name="$1"; shift
  echo "=== $name ==="
  local s=$(date +%s)
  if ! "$@"; then
    echo "FAIL  $name  ($(( $(date +%s) - s ))s)"; exit 1
  fi
  echo "ok    $name  ($(( $(date +%s) - s ))s)"; echo
}

phase 'fmt --check' cargo fmt --check
phase 'clippy'      cargo clippy --all-targets --workspace -- -D warnings
if [ "$SKIP_TESTS" -eq 0 ]; then
  if [ "$NO_GPU" -eq 0 ]; then
    phase 'test' cargo test --workspace
  else
    phase 'test (cpu crates)' cargo test --workspace \
      --exclude galaxy-gpu --exclude galaxy-render --exclude galaxy-xtask
    # xtask: every test binary except the GPU-gated simulate_gpu_* pair.
    phase 'test (xtask, cpu)' cargo test -p galaxy-xtask --lib \
      --test adaptive_producibility --test cfl_guard --test individual_producibility \
      --test scenario_build --test scenario_gas --test simulate_adaptive_wiring \
      --test simulate_adiabatic_wiring --test simulate_individual_wiring \
      --test simulate_sf_wiring --test simulate_snapshots
  fi
fi
echo "GATE GREEN  ($(( $(date +%s) - t0 ))s total)"
