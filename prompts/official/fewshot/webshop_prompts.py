"""WebShop prompt constants.

SYSTEM_PROMPT  : role system_prompt in YAML topology config.
FEW_SHOT_EXAMPLE : injected as task_config["few_shots"] into the first user
                   message only (step 0).  Sourced verbatim from FoA/LATS.
"""

# ------------------------------------------------------------------ #
# System prompt — goes into topology.roles[n].system_prompt in YAML  #
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """\
You are a shopping agent navigating WebShop to find and purchase a product \
that exactly matches the given instruction.

Available actions:
  search[query]   — search for products using keywords
  click[button]   — click a button, product ASIN, option value, or sub-page name
  think[text]     — reason silently before acting (no environment effect)

Navigation flow:
  Home → search[...] → Search results → click[ASIN] → Item page
       → click[option] (repeat for each required option)
       → click[Buy Now] → Done

Rules:
  - Price must be strictly below the stated limit.
  - You MUST select ALL required options before clicking Buy Now.
  - Output exactly one action per turn in the format shown above.\
"""

# ------------------------------------------------------------------ #
# Few-shot example — verbatim from FoA / LATS                         #
# ------------------------------------------------------------------ #

FEW_SHOT_EXAMPLE = """\
Here is an example of how to complete a WebShop task:

Webshop
Instruction:
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars
[Search]

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation:
[Back to Search]
Page 1 (Total results: 50)
[Next >]
[B078GWRC1J]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce
$10.99
[B078GTKVXY]
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce
$10.99
[B08KBVJ4XN]
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack)
$15.95

Action: think[B078GWRC1J and B078GTKVXY are bright citrus deodorant less than 50 dollars. I can check B078GWRC1J first.]
Observation: OK.

Action: click[B078GWRC1J]
Observation:
[Back to Search]
[< Prev]
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce
Price: $10.99
Rating: N.A.
[Description]
[Features]
[Reviews]
[Buy Now]

Action: think[The item has options 'bright citrus' and '3 ounce (pack of 1)' which match the instruction. Price $10.99 < $50.00.]
Observation: OK.

Action: click[bright citrus]
Observation: You have clicked bright citrus.

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1).

Action: click[Buy Now]

Now solve the following task using the same format. State only the next action.\
"""
