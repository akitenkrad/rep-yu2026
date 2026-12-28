#!/bin/bash
# Start the WebShop server on 127.0.0.1:3000 and wait until the catalogue is loaded.
# Usage: serve.sh [data directory]   (contains items_*.json, index/indexes and state/)
set -euo pipefail
W=$(cd "${1:-$(dirname "$0")/../../data/webshop}" && pwd)
mkdir -p "$W/state"
docker run -d --rm --name yu2026-webshop -p 127.0.0.1:3000:3000 -e PYTHONHASHSEED=0 \
  -v "$W:/webshop/data:ro" -v "$W/index/indexes:/webshop/search_engine/indexes:ro" \
  -v "$W/state:/state" yu2026-webshop >/dev/null
for _ in $(seq 1 60); do curl -s -o /dev/null http://127.0.0.1:3000/static/x && break; sleep 1; done
curl -sf -m 900 -o /dev/null http://127.0.0.1:3000/fixed_5_0
echo ready
