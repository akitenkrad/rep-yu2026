"""Apply the replication's edits to the pinned official WebShop checkout.

1. app.py: read the goal index from `fixed_{goal}_{agent}` (required by the official MAS-SAS README).
2. app.py: seed Python's RNG before loading products, because the price of an item with a price
   range and each goal's price cap are drawn before the official `random.seed(233)`. Unseeded,
   both change on every server start.
3. app.py: freeze the shuffled goal list and the drawn prices to disk, and reuse them if present.
4. utils.py: use the full catalogue instead of the 1,000-product subset.
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def edit(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        assert text.count(old) == 1, (path, old, text.count(old))
        text = text.replace(old, new)
    path.write_text(text)


edit(root / "web_agent_site/app.py", [
    ("goal_dix = int(session_id.split('_')[-1])", "goal_dix = int(session_id.split('_')[1])"),
    ("    if search_engine is None:\n", "    if search_engine is None:\n        random.seed(233)\n"),
    ("        weights = [goal['weight'] for goal in goals]\n",
     "        goals, product_prices = freeze(goals, product_prices)\n"
     "        weights = [goal['weight'] for goal in goals]\n"),
    ("app = Flask(__name__)\n",
     "app = Flask(__name__)\n\n"
     "def freeze(goals, prices):\n"
     "    path = Path('/state/goals.json')\n"
     "    if path.exists():\n"
     "        saved = json.loads(path.read_text())\n"
     "        return saved['goals'], saved['prices']\n"
     "    tmp = path.with_suffix('.tmp')\n"
     "    tmp.write_text(json.dumps({'goals': goals, 'prices': prices}, sort_keys=True))\n"
     "    tmp.rename(path)\n"
     "    return goals, prices\n"),
])
edit(root / "web_agent_site/utils.py", [
    ("../data/items_ins_v2_1000.json", "../data/items_ins_v2.json"),
    ("../data/items_shuffle_1000.json", "../data/items_shuffle.json"),
])
