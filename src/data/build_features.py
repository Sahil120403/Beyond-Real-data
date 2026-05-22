import pandas as pd

def build_features():

    df = pd.read_csv("data/processed/cleaned_dataset.csv")

    # target column
    target = "prognosis"

    symptom_cols = [col for col in df.columns if col != target]

    all_symptoms = set()

    for col in symptom_cols:
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        all_symptoms.update(vals.tolist())

    all_symptoms = sorted(list(all_symptoms))

    print("Total unique symptoms:", len(all_symptoms))

    rows = []

    for _, row in df.iterrows():

        symptoms = set()

        for col in symptom_cols:
            val = str(row[col]).strip()
            if val != "":
                symptoms.add(val)

        binary_row = {s: 1 if s in symptoms else 0 for s in all_symptoms}
        binary_row["prognosis"] = row[target]

        rows.append(binary_row)

    binary_df = pd.DataFrame(rows)

    print("Binary dataset shape:", binary_df.shape)
    print(binary_df.head())

    binary_df.to_csv("data/processed/binary_dataset.csv", index=False)

    print("Saved → data/processed/binary_dataset.csv")


if __name__ == "__main__":
    build_features()