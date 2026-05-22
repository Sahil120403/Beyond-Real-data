import pandas as pd
from sklearn.utils import resample

# load dataset
df = pd.read_csv("data/processed/binary_dataset.csv")

# show available diseases
diseases = sorted(df["prognosis"].unique())

print("\nAvailable diseases:")
for d in diseases:
    print("-", d)

# ask user to choose
disease_name = input("\nEnter disease name: ")

if disease_name not in diseases:
    print("\nDisease not found in dataset.")
    exit()

# filter selected disease
disease_df = df[df["prognosis"] == disease_name]

print("\nOriginal rows:", len(disease_df))

# ask how many synthetic rows to generate
n = int(input("How many synthetic rows to generate? "))

# generate synthetic rows
extra = resample(
    disease_df,
    replace=True,
    n_samples=n,
    random_state=42
)

# combine
new_df = pd.concat([disease_df, extra], ignore_index=True)

print("\nSynthetic rows generated:", len(extra))
print("Final rows:", len(new_df))

print("\nOriginal dataset size:", len(df))
print("After augmentation:", len(new_df))

print("\nSample synthetic rows:")
print(extra.head())
