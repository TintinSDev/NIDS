from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = Path("data/interim/cicids2017_clean.parquet")
OUTPUT = Path("data/processed/v4")

SEED = 42
EXPECTED = {
    "Benign", "DoS/DDoS", "Brute Force", "PortScan",
    "Web Attack", "Infiltration", "Botnet",
}

def main():
    df = pd.read_parquet(SOURCE)

    df = df[df["attack_family"].isin(EXPECTED)].copy()
    df = df.drop_duplicates(
        subset=["source_file", "source_row"]
    )

    counts = df["attack_family"].value_counts()

    missing = EXPECTED - set(counts.index)
    if missing:
        raise ValueError(f"Missing classes: {sorted(missing)}")

    if counts.min() < 10:
        raise ValueError(f"Insufficient samples: {counts.to_dict()}")

    train, remaining = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["attack_family"],
    )

    calibration, remaining = train_test_split(
        remaining,
        test_size=2/3,
        random_state=SEED,
        stratify=remaining["attack_family"],
    )

    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=SEED,
        stratify=remaining["attack_family"],
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    partitions = {
        "train": train,
        "calibration": calibration,
        "val": validation,
        "test": test,
    }

    identities = []

    for name, part in partitions.items():
        part.to_parquet(OUTPUT / f"{name}.parquet", index=False)
        identities.append(
            set(zip(part["source_file"], part["source_row"]))
        )

    for i in range(len(identities)):
        for j in range(i + 1, len(identities)):
            if identities[i] & identities[j]:
                raise ValueError("Source-row leakage detected")

    print("V4 DATASET READY")
    print("Total rows:", f"{len(df):,}")
    print("\nClass counts:")
    print(counts.to_string())
    print("\nPartition sizes:")
    for name, part in partitions.items():
        print(f"{name:12}: {len(part):,}")

if __name__ == "__main__":
    main()
