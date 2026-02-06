import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/cmapss")
OUT_PATH = Path("data/cmapss.parquet")

def load_fd001(split: str) -> pd.DataFrame:
    file_map = {
        "train": RAW_DIR / "train_FD001.txt",
        "test": RAW_DIR / "test_FD001.txt",
        "rul": RAW_DIR / "RUL_FD001.txt",
    }

    if split in ("train", "test"):
        df = pd.read_csv(file_map[split], sep=r"\s+", header=None)
        cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
        df = df.iloc[:, :len(cols)]
        df.columns = cols
        df["split"] = split
        return df

    rul = pd.read_csv(file_map["rul"], sep=r"\s+", header=None)
    return rul.iloc[:, 0]

def attach_rul(train, test, rul_end):
    max_cycle = train.groupby("unit")["cycle"].max()
    train["RUL"] = train.apply(lambda r: max_cycle[r["unit"]] - r["cycle"], axis=1)

    max_cycle_test = test.groupby("unit")["cycle"].max()
    rul_map = {i+1: rul_end.iloc[i] for i in range(len(rul_end))}
    test["RUL"] = test.apply(lambda r: max_cycle_test[r["unit"]] - r["cycle"] + rul_map[r["unit"]], axis=1)

    return train, test

def main():
    train = load_fd001("train")
    test = load_fd001("test")
    rul = load_fd001("rul")

    train, test = attach_rul(train, test, rul)
    df = pd.concat([train, test], ignore_index=True)

    df.to_parquet(OUT_PATH, index=False)
    print("✅ Parquet created at", OUT_PATH)
    print("Shape:", df.shape)

if __name__ == "__main__":
    main()
