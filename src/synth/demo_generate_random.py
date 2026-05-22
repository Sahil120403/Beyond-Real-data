import pandas as pd
from sklearn.utils import resample

def main():
    df = pd.read_csv("data/processed/binary_dataset.csv")

    disease_name = df["prognosis"].sample(random_state=42).iloc[0]
    disease_df = df[df["prognosis"] == disease_name]

    synthetic_rows = 50

    extra = resample(
        disease_df,
        replace=True,
        n_samples=synthetic_rows,
        random_state=42
    )

    new_df = pd.concat([disease_df, extra], ignore_index=True)

    print("\n=== RANDOM DISEASE DEMO ===")
    print("Selected disease:", disease_name)
    print("Original rows:", len(disease_df))
    print("Synthetic rows generated:", len(extra))
    print("Final rows:", len(new_df))

    print("\nSample synthetic rows:")
    print(extra.head())

if __name__ == "__main__":
    main()