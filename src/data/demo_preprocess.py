import pandas as pd

def main():
    df = pd.read_csv("data/raw/dataset.csv")

    print("\n=== ORIGINAL DATA ===")
    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head())

    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    df = df.fillna("")

    if "Disease" in df.columns:
        df = df.rename(columns={"Disease": "prognosis"})
    elif "disease" in df.columns:
        df = df.rename(columns={"disease": "prognosis"})

    print("\n=== CLEANED DATA ===")
    print("Shape:", df.shape)
    print("\nFirst 5 cleaned rows:")
    print(df.head())

if __name__ == "__main__":
    main()