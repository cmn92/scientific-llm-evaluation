import json
from pathlib import Path
from collections import defaultdict

costs = defaultdict(float)
requests = defaultdict(int)

files = (
    list(Path("results").glob("*.json"))
    + list(Path("results").glob("*.partial"))
)

for filename in files:

    with open(filename) as f:
        records = json.load(f)

    for r in records:

        if r.get("backend") != "openrouter":
            continue

        usage = r.get("metadata", {}).get("usage") or {}
        cost = float(usage.get("cost") or 0)

        model = r["model"]

        costs[model] += cost
        requests[model] += 1

print("\nAPI EXPENDITURE")
print("-" * 60)

for model, cost in costs.items():

    print(f"\nModel: {model}")
    print(f"Requests: {requests[model]}")
    print(f"Total cost: ${cost:.6f}")
    print(f"Cost per request: ${cost/requests[model]:.6f}")

print(f"\nTotal recorded expenditure: ${sum(costs.values()):.6f}")