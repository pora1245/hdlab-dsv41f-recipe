#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Verifies a running hdlab-dsv41f server with tests/verify_all.sh from the HDLAB checkout built
# into the image (/opt/hdlab), so the checks always match the built extensions. It runs on this
# host: /health and /v1/models, a deterministic completion, optional GSM8K (GSM8K_FILE, c=1 then
# c=24), the installed libraries (read inside the container) and the kernel Xid log. Every check
# ends PASS, FAIL or SKIPPED; an unreadable kernel log is SKIPPED, never "Xid=0".
# verify_all.sh settings pass through the environment, e.g.
#   GSM8K_FILE=/path/to/gsm8k.jsonl STRICT=1 ./scripts/verify.sh
set -euo pipefail

CONTAINER_NAME=${CONTAINER_NAME:-hdlab-dsv41f}
export URL=${URL:-http://127.0.0.1:${PORT:-8000}}
export CONTAINER=${CONTAINER:-$CONTAINER_NAME}

if [[ -z ${IMAGE:-} ]]; then
  if ! IMAGE=$(docker container inspect -f '{{.Image}}' "$CONTAINER") || [[ -z $IMAGE ]]; then
    echo "verify.sh: cannot determine the image of container '$CONTAINER'" >&2
    exit 1
  fi
fi
export IMAGE

# Compose passes its comma-separated selection as a single DeviceIDs entry.
# The bundled verifier compares individual entries when checking server overlap.
if [[ ${GPU_TEST_FORCE:-0} != 1 &&
      ( ${RUN_PCIE_TEST:-0} == 1 || ${RUN_SM80_KERNEL_TEST:-0} == 1 ) ]]; then
  if ! assignment=$(docker container inspect -f '{{.State.Running}}{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{"\n"}}{{.}}{{end}}{{end}}' "$CONTAINER"); then
    echo "verify.sh: cannot check GPU ownership for container '$CONTAINER'" >&2
    exit 1
  fi
  if [[ $assignment == true$'\n'*','* ]]; then
    echo "verify.sh: stop container '$CONTAINER' and set CHECK_SERVER=0 before testing its Compose GPUs" >&2
    exit 1
  fi
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if ! docker cp "$CONTAINER:/opt/hdlab/tests" "$tmp/" >/dev/null 2>&1 || [[ ! -f $tmp/tests/verify_all.sh ]]; then
  echo "verify.sh: cannot copy /opt/hdlab/tests from container '$CONTAINER' (is it running?)" >&2
  exit 1
fi
bash "$tmp/tests/verify_all.sh"
