#!/bin/bash
# Build the full-catalogue Lucene index (same text and indexer flags as the official
# convert_product_file_format.py and run_indexing.sh).
#
# The official script also embeds each whole product record in the stored document. The server
# reads only its `id` back (engine.py, get_top_n_product_from_keywords), so the record is left
# out. It is not indexed, hence rankings do not change.
set -euo pipefail
cd /webshop/search_engine
mkdir -p /index/resources
python - <<'PY'
import json, sys
sys.path.insert(0, "../")
from web_agent_site.utils import DEFAULT_FILE_PATH
from web_agent_site.engine.engine import load_products

products, *_ = load_products(filepath=DEFAULT_FILE_PATH)
print("products", len(products), flush=True)
with open("/index/resources/documents.jsonl", "w") as f:
    for p in products:
        options = ", and ".join(f"{k}: {', '.join(v)}" for k, v in p.get("options", {}).items())
        text = " ".join([p["Title"], p["Description"], p["BulletPoints"][0], options]).lower()
        f.write(json.dumps({"id": p["asin"], "contents": text}) + "\n")
PY
wc -l /index/resources/documents.jsonl
python -m pyserini.index.lucene --collection JsonCollection --input /index/resources \
  --index /index/indexes --generator DefaultLuceneDocumentGenerator --threads 1 \
  --storePositions --storeDocvectors --storeRaw
rm -r /index/resources
