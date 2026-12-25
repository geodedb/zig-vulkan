#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the integration tests on every Vulkan device with the Khronos validation
# layer, including synchronization validation, and fail if it reports anything.
# Set VK_DRIVER_FILES to test one driver, for example that of lavapipe:
#   VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json scripts/test-validated.sh
# TEST_TIMEOUT is the time limit for each test program in seconds, 900 if unset.
# Usage: test-validated.sh [zig build options]
set -euo pipefail
cd "$(dirname "$0")/.."
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT

zig build install-tests --prefix "$work/out" "$@"

export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
# Each of the two is for some versions of the layer.
export VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_REPORT_FLAGS=error,warn,perf
# See tests/keep_drivers.zig. Without a device there would be nothing to report.
export VULKAN_TEST_VALIDATION=1
export VULKAN_TEST_MIN_DEVICES="${VULKAN_TEST_MIN_DEVICES:-1}"

# The programs run by themselves and not in `zig build`, which talks to them
# over their standard output. The layer writes there too, and both would hang.
failed=0
for name in integration-tests device-tests; do
  log="$work/$name.log"
  status=0
  timeout -k 10 "${TEST_TIMEOUT:-900}" "$work/out/tests/$name" >"$log" 2>&1 </dev/null || status=$?
  if grep -aE 'Validation (Performance )?(Error|Warning)|VUID-|SYNC-HAZARD' "$log"; then
    echo "$name: the validation layer reported the above" >&2
    failed=1
  elif [ "$status" -ne 0 ]; then
    cat "$log" >&2
    echo "$name: exit status $status (124 is the time limit)" >&2
    failed=1
  else
    tail -n 1 "$log"
  fi
done
exit "$failed"
