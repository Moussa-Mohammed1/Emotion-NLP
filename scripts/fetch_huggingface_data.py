from pathlib import Path
from datasets import load_dataset


def download_emotion_dataset(
    output_dir: str = str(Path(__file__).resolve().parents[1] / "data" / "raw"),
) -> None:
    raw_dir = Path(output_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("dair-ai/emotion")
    label_names = dataset["train"].features["label"].names

    for split_name, split_ds in dataset.items():
        df = split_ds.to_pandas()
        df["label_name"] = df["label"].map(lambda idx: label_names[idx])

        csv_path = raw_dir / f"{split_name}.csv"
        parquet_path = raw_dir / f"{split_name}.parquet"

        df.to_csv(csv_path, index=False, encoding="utf-8")
        df.to_parquet(parquet_path, index=False)

        print(f"Saved {split_name}: {len(df)} rows -> {csv_path} and {parquet_path}")


if __name__ == "__main__":
    download_emotion_dataset()