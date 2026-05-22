import pandas as pd
from sklearn.utils import resample

def main():
    df = pd.read_csv("data/processed/binary_dataset.csv")

    print("\n=== ORIGINAL DATASET ===")
    print("Shape:", df.shape)
    print("\nOriginal class counts:")
    print(df["prognosis"].value_counts().head())

    target_per_class = 150
    synthetic_parts = []

    print("\n=== GENERATING SYNTHETIC DATA ===")

    for disease, group in df.groupby("prognosis"):
        current_count = len(group)
        extra_needed = max(0, target_per_class - current_count)

        print(f"\nDisease: {disease}")
        print("Original rows:", current_count)
        print("Synthetic rows to add:", extra_needed)

        if extra_needed > 0:
            extra = resample(
                group,
                replace=True,
                n_samples=extra_needed,
                random_state=42
            )
            augmented_group = pd.concat([group, extra], ignore_index=True)
        else:
            augmented_group = group.copy()

        synthetic_parts.append(augmented_group)

    synthetic_df = pd.concat(synthetic_parts, ignore_index=True)

    print("\n=== FINAL SYNTHETIC DATASET ===")
    print("Final shape:", synthetic_df.shape)
    print("\nFinal class counts:")
    print(synthetic_df["prognosis"].value_counts().head())

if __name__ == "__main__":
    main()