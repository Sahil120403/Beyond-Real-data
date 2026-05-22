import pandas as pd


def preprocess_dataset():
    df = pd.read_csv("data/raw/dataset.csv")

    print("Original shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # remove extra spaces from all string cells
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

    # fill missing symptom values with empty string
    df = df.fillna("")

    # rename target column if needed
    if "Disease" in df.columns:
        df = df.rename(columns={"Disease": "prognosis"})
    elif "disease" in df.columns:
        df = df.rename(columns={"disease": "prognosis"})

    print("\nAfter cleaning:")
    print(df.head())

    # save cleaned copy
    df.to_csv("data/processed/cleaned_dataset.csv", index=False)
    print("\nSaved: data/processed/cleaned_dataset.csv")

    return df


if __name__ == "__main__":
    preprocess_dataset()