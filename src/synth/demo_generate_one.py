import pandas as pd
from sklearn.utils import resample

def main():
    df = pd.read_csv("data/processed/binary_dataset.csv")

    diseases = sorted(df["prognosis"].unique())

    print("\nAvailable diseases:")
    for d in diseases:
        print("-", d)

    disease_name = input("\nEnter disease name: ")

    if disease_name not in diseases:
        print("Disease not found.")
        return

    disease_df = df[df["prognosis"] == disease_name]

    print("\n=== SELECTED DISEASE ===")
    print("Disease:", disease_name)
    print("Original rows:", len(disease_df))

    n = int(input("How many synthetic rows to generate? "))

    extra = resample(
        disease_df,
        replace=True,
        n_samples=n,
        random_state=42
    )

    new_df = pd.concat([disease_df, extra], ignore_index=True)

    print("\nSynthetic rows generated:", len(extra))
    print("Final rows:", len(new_df))

    print("\nSample generated rows:")
    print(extra.head())

if __name__ == "__main__":
    main()