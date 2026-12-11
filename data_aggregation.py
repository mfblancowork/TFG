from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FOLDER = PROJECT_ROOT / "data" / "synthetic" / "generated_results"
OUTPUT_FOLDER = PROJECT_ROOT / "data" / "synthetic" / "aggregation_results"


def aggregate_csv(data: pd.DataFrame) -> pd.Series:
    """Count trips for each type, origin, and destination combination."""
    return (
        data.groupby(["Type", "Origin", "End"])
        .size()
        .rename("num_travels")
    )


def aggregate_aggregations(per_file: pd.DataFrame) -> pd.DataFrame:
    """Mean per-file counts for each type, origin, and destination."""
    return (
        per_file.groupby(["Type", "Origin", "End"], as_index=False)["num_travels"]
        .mean()
    )


def aggregate_folder(input_folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_files = sorted(input_folder.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_folder}")

    summaries = []
    for csv_file in csv_files:
        summary = aggregate_csv(pd.read_csv(csv_file)).reset_index()
        summary.insert(0, "file", csv_file.stem)
        summaries.append(summary)

    per_file = pd.concat(summaries, ignore_index=True)
    return per_file, aggregate_aggregations(per_file)


def main() -> None:
    per_file, overall = aggregate_folder(INPUT_FOLDER)
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    per_file.to_csv(OUTPUT_FOLDER / "per_file_aggregations.csv", index=False)
    overall.to_csv(OUTPUT_FOLDER / "overall_aggregation.csv", index=False)


if __name__ == "__main__":
    main()

