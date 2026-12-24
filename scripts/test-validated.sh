#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the integration tests on every Vulkan device with the Khronos validation
# layer, including synchronization validation, and fail if it reports anything
# but races between queues.
# Set VK_DRIVER_FILES to test one driver, for example that of lavapipe:
#   VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json scripts/test-validated.sh
# Usage: test-validated.sh [zig build options]
set -euo pipefail
cd "$(dirname "$0")/.."
log="$(mktemp)"
trap 'rm -f -- "$log"' EXIT

export VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
# Each of the two is for some versions of the layer.
export VK_LAYER_VALIDATE_SYNC=1
export VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
export VK_LAYER_REPORT_FLAGS=error,warn,perf

status=0
zig build test-integration "$@" >"$log" 2>&1 || status=$?
# Older versions of the layer, 1.3.275 for example, do not support timeline
# semaphores: after two signals they still take a wait to be for the first, and
# report work of the second as racing.
racing="$(grep -acE 'SYNC-HAZARD-[A-Z-]*RACING' "$log" || true)"
if [ "$racing" -ne 0 ]; then
  echo "note: $racing reports of races between queues, which can be false" >&2
fi
if grep -aE 'Validation (Performance )?(Error|Warning)|VUID-|SYNC-HAZARD' "$log" |
  grep -avE 'SYNC-HAZARD-[A-Z-]*RACING'; then
  echo "the validation layer reported the above" >&2
  exit 1
fi
if [ "$status" -ne 0 ]; then
  cat "$log" >&2
  exit "$status"
fi
echo "passed"
