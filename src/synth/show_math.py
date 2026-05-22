import pandas as pd

df = pd.read_csv("data/processed/binary_dataset.csv")

classes = df["prognosis"].nunique()
samples_per_class = df["prognosis"].value_counts().iloc[0]

target_per_class = 150

extra_per_class = target_per_class - samples_per_class
total_extra = classes * extra_per_class

print("Number of diseases:", classes)
print("Samples per disease:", samples_per_class)
print("Extra samples per disease:", extra_per_class)

print("\nTotal synthetic rows generated:", total_extra)

print("\nOriginal dataset size:", len(df))
print("Final dataset size:", len(df) + total_extra)