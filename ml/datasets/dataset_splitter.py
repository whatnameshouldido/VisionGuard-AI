
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_ROOT / "artifacts" / "eda" / "image_metadata.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42

LABEL_MAP = {
    "FreshApple": 0,
    "RottenApple": 1
}


def load_original_dataset():

    df = pd.read_csv(METADATA_PATH)

    df = df[
        (df["dataset_type"] == "original")
        & (df["is_valid"] == True)
    ].copy()

    df["label"] = df["class_name"].map(LABEL_MAP)

    if df["label"].isna().any():
        raise ValueError("Unknown class found.")

    df["label"] = df["label"].astype(int)

    # 다른 컴퓨터에서도 사용할 수 있도록 상대 경로 저장
    df["file_path"] = df["file_path"].apply(
        lambda path: Path(path)
        .relative_to(PROJECT_ROOT)
        .as_posix()
    )

    df = df.sort_values("file_path").reset_index(drop=True)

    return df


def split_dataset(df):

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=RANDOM_STATE
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE
    )

    return train_df, val_df, test_df


def validate_splits(train_df, val_df, test_df):

    train_paths = set(train_df["file_path"])
    val_paths = set(val_df["file_path"])
    test_paths = set(test_df["file_path"])

    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)

    print("No overlapping file paths found.")


def save_splits(train_df, val_df, test_df):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = ["file_path", "class_name", "label"]

    datasets = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }

    for name, df in datasets.items():

        output_path = OUTPUT_DIR / f"{name}.csv"

        df[columns].to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(f"\n{name.upper()} Dataset: {len(df)} images")
        print(df["class_name"].value_counts())


def main():

    df = load_original_dataset()

    print(f"Total Original Images: {len(df)}")

    train_df, val_df, test_df = split_dataset(df)

    validate_splits(train_df, val_df, test_df)

    save_splits(train_df, val_df, test_df)

    print("\nDataset split completed.")


if __name__ == "__main__":
    main()
