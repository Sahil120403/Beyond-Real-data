import pandas as pd

def main():
    raw_df = pd.read_csv("data/text/raw/odia_text.csv")
    aug_df = pd.read_csv("data/text/synthetic/odia_augmented_dataset.csv")

    print("\n=== ODIA TEXT COMPARISON ===")
    print("Raw rows:", len(raw_df))
    print("Augmented rows:", len(aug_df))
    print("Increase:", len(aug_df) - len(raw_df))

    print("\nRaw label distribution:")
    print(raw_df["label"].value_counts())

    print("\nAugmented label distribution:")
    print(aug_df["label"].value_counts())

if __name__ == "__main__":
    main()