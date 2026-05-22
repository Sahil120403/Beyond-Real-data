import pandas as pd

TARGET_ROWS = 400

df = pd.read_csv("data/processed/binary_dataset.csv")

if "prognosis" in df.columns:
    classes = df["prognosis"].unique()
    per_class = max(1, TARGET_ROWS // len(classes))

    parts = []
    for cls in classes:
        cls_df = df[df["prognosis"] == cls]
        take_n = min(len(cls_df), per_class)
        parts.append(cls_df.sample(n=take_n, random_state=42))

    reduced_df = pd.concat(parts, ignore_index=True)
else:
    reduced_df = df.sample(n=min(TARGET_ROWS, len(df)), random_state=42)

reduced_df.to_csv("data/processed/binary_dataset_small.csv", index=False)

print("Original shape:", df.shape)
print("Reduced shape:", reduced_df.shape)
print("Saved: data/processed/binary_dataset_small.csv")