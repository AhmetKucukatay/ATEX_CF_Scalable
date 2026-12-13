import json
import sys

FIELDS = ["success", "explanation_size", "original_pred", "new_pred",
          "added_edges", "removed_edges", "epochs"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["target_node"]: r for r in json.load(f)}


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
diff = [n for n in common if any(a[n][k] != b[n][k] for k in FIELDS)]
print(f"common: {len(common)} | only A: {len(set(a) - set(b))} | "
      f"only B: {len(set(b) - set(a))} | different: {len(diff)}")
for n in diff[:10]:
    print(n, {k: (a[n][k], b[n][k]) for k in FIELDS if a[n][k] != b[n][k]})