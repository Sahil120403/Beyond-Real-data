import pandas as pd
from sklearn.utils import resample

def show_synthetic_generation():
    df = pd.read_csv("data/processed/binary_dataset.csv")

    print("\n========== ORIGINAL DATASET ==========")
    print("Original shape:", df.shape)

    class_counts = df["prognosis"].value_counts()
    print("\nOriginal class counts:")
    print(class_counts)

    target_per_class = 150
    print("\nTarget rows per disease:", target_per_class)

    synthetic_parts = []

    for disease, group in df.groupby("prognosis"):
        current_count = len(group)
        extra_needed = max(0, target_per_class - current_count)

        print("\n--------------------------------------")
        print("Disease:", disease)
        print("Current rows:", current_count)
        print("Synthetic rows needed:", extra_needed)

        if extra_needed > 0:
            extra = resample(
                group,
                replace=True,
                n_samples=extra_needed,
                random_state=42
            )

            print("\nSample original rows:")
            print(group.head(2))

            print("\nSample generated synthetic rows:")
            print(extra.head(2))

            augmented_group = pd.concat([group, extra], ignore_index=True)
        else:
            print("No synthetic rows needed.")
            augmented_group = group.copy()

        synthetic_parts.append(augmented_group)

    synthetic_df = pd.concat(synthetic_parts, ignore_index=True)

    print("\n========== FINAL SYNTHETIC DATASET ==========")
    print("Synthetic dataset shape:", synthetic_df.shape)

    print("\nFinal class counts:")
    print(synthetic_df["prognosis"].value_counts())

    synthetic_df.to_csv("data/synthetic/synthetic_dataset_demo.csv", index=False)
    print("\nSaved demo synthetic dataset to:")
    print("data/synthetic/synthetic_dataset_demo.csv")


if __name__ == "__main__":
    show_synthetic_generation()