#!/usr/bin/env bash
# Quick verification script for a running hdlab-dsv41f server.
set -euo pipefail

URL=${URL:-http://127.0.0.1:8000}

echo "[1/3] Checking $URL/health ..."
curl -sf "$URL/health" >/dev/null && echo "  OK"

MODEL_ID=$(curl -sf "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
echo "[2/3] Deterministic completion check (model=$MODEL_ID) ..."
python3 - "$URL" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
url, model = sys.argv[1], sys.argv[2]
req = urllib.request.Request(
    f"{url}/v1/chat/completions",
    data=json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "temperature": 0.0,
        "max_tokens": 128,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    resp = json.loads(r.read().decode())
txt = resp["choices"][0]["message"].get("content") or ""
print(f"  Output: {txt.strip()!r}")
assert "391" in txt, f"Expected 391, got {txt!r}"
print("  PASS")
PY

echo "[3/3] Checking kernel NVRM Xid count ..."
if command -v dmesg >/dev/null 2>&1; then
  xids=$(dmesg 2>/dev/null | grep -c "NVRM: Xid" || true)
  echo "  NVRM Xid count: $xids"
else
  echo "  dmesg not available (skipped)"
fi
