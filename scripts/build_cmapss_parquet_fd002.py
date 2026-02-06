import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/cmapss")
OUT_PATH = Path("data/cmapss_fd002.parquet")

def load_file(name: str):
    return pd.read_csv(RAW_DIR / name, sep=r"\s+", header=None)

def main():
    train = load_file("train_FD002.txt")
    test  = load_file("test_FD002.txt")
    rul   = load_file("RUL_FD002.txt").iloc[:,0]

    cols = ["unit","cycle","op1","op2","op3"] + [f"s{i}" for i in range(1,22)]

    train = train.iloc[:, :len(cols)]
    train.columns = cols
    train["split"] = "train"

    test = test.iloc[:, :len(cols)]
    test.columns = cols
    test["split"] = "test"

    # RUL for train
    max_cycle = train.groupby("unit")["cycle"].max()
    train["RUL"] = train.apply(lambda r: max_cycle[r["unit"]] - r["cycle"], axis=1)

    # RUL for test
    max_cycle_test = test.groupby("unit")["cycle"].max()
    units_sorted = sorted(test["unit"].unique())
    rul_map = {u: int(rul.iloc[i]) for i, u in enumerate(units_sorted)}

    test["RUL"] = test.apply(
        lambda r: max_cycle_test[r["unit"]] - r["cycle"] + rul_map[r["unit"]],
        axis=1
    )

    df = pd.concat([train, test], ignore_index=True)
    df.to_parquet(OUT_PATH, index=False)

    print("✅ Wrote", OUT_PATH, "with shape", df.shape)

if __name__ == "__main__":
    main()
