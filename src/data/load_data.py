import pandas as pd

df = pd.read_csv("data/raw/dataset.csv")

print("Dataset loaded successfully")
print("Shape:", df.shape)
print(df.head())