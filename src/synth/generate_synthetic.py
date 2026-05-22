import os
import pandas as pd
from sklearn.utils import resample

ROWS_TO_ADD_EACH_RUN = 200

def generate_synthetic():
    df = pd.read_csv("data/processed/binary_dataset_small.csv")

    if "prognosis" not in df.columns:
        raise ValueError("Column 'prognosis' not found in dataset.")

    classes = df["prognosis"].unique()
    num_classes = len(classes)

    rows_per_class = ROWS_TO_ADD_EACH_RUN // num_classes
    remainder = ROWS_TO_ADD_EACH_RUN % num_classes

    synthetic_parts = []

    for i, disease in enumerate(classes):
        group = df[df["prognosis"] == disease]

        extra_needed = rows_per_class
        if i < remainder:
            extra_needed += 1

        synthetic_group = resample(
            group,
            replace=True,
            n_samples=extra_needed,
            random_state=42
        )

        synthetic_parts.append(synthetic_group)

    new_synthetic_df = pd.concat(synthetic_parts, ignore_index=True)

    output_path = "data/synthetic/synthetic_dataset_small.csv"

    if os.path.exists(output_path):
        old_df = pd.read_csv(output_path)
        final_df = pd.concat([old_df, new_synthetic_df], ignore_index=True)
    else:
        final_df = new_synthetic_df.copy()

    final_df.to_csv(output_path, index=False)

    print("New synthetic rows added this run:", len(new_synthetic_df))
    print("Total synthetic rows now:", len(final_df))
    print("Saved:", output_path)

if __name__ == "__main__":
    generate_synthetic()