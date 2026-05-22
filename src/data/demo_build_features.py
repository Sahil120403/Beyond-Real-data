import pandas as pd

def main():
    df = pd.read_csv("data/processed/cleaned_dataset.csv")

    target = "prognosis"
    symptom_cols = [c for c in df.columns if c != target]

    all_symptoms = set()
    for col in symptom_cols:
        vals = df[col].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        all_symptoms.update(vals.tolist())

    all_symptoms = sorted(list(all_symptoms))

    print("\n=== FEATURE GENERATION ===")
    print("Total unique symptoms:", len(all_symptoms))
    print("\nFirst 15 symptoms:")
    print(all_symptoms[:15])

    first_row = df.iloc[0]
    present = []

    for col in symptom_cols:
        val = str(first_row[col]).strip()
        if val != "":
            present.append(val)

    print("\nSymptoms present in first row:")
    print(present)

    binary_row = {s: 1 if s in present else 0 for s in all_symptoms}
    binary_row["prognosis"] = first_row[target]

    print("\nBinary encoded example row:")
    sample_items = list(binary_row.items())[:20]
    for k, v in sample_items:
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()