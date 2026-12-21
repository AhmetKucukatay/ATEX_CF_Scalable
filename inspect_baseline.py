import pandas as pd

df = pd.read_csv(
    "results/benchmark/cora/seed_104/"
    "baseline/per_node.csv"
)

print(df.groupby("success")[
    ["time", "epochs", "optimization_time"]
].mean())

print(
    df.sort_values("time", ascending=False)
      .head(10)
)

failed = df[~df["success"]]

print(
    "Failure runtime percentage:",
    100 * failed["time"].sum() / df["time"].sum()
)
