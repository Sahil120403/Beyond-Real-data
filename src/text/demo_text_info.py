import pandas as pd

def main():
    raw_df = pd.read_csv("data/text/raw/odia_text.csv")
    syn_df = pd.read_csv("data/text/synthetic/odia_generated_only.csv")
    final_df = pd.read_csv("data/text/synthetic/odia_augmented_dataset.csv")

    print("\n=== ODIA TEXT DATASET INFO ===")
    print("Raw rows:", len(raw_df))
    print("Generated-only rows:", len(syn_df))
    print("Final rows:", len(final_df))

    print("\nRaw label counts:")
    print(raw_df["label"].value_counts())

    print("\nFinal label counts:")
    print(final_df["label"].value_counts())

    print("\nSample generated text:")
    print(syn_df.head())

if __name__ == "__main__":
    main()