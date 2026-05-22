import os
import random
import pandas as pd

os.makedirs("data/text/synthetic", exist_ok=True)

raw_path = "data/text/raw/odia_text.csv"
generated_path = "data/text/synthetic/odia_generated_only.csv"
final_path = "data/text/synthetic/odia_augmented_dataset.csv"

df = pd.read_csv(raw_path)

synthetic_per_sentence = 12

def augment(text):
    words = text.split()
    if len(words) > 2:
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]
    return " ".join(words)

new_rows = []

for _, row in df.iterrows():
    for _ in range(synthetic_per_sentence):
        new_text = augment(row["text"])
        new_rows.append({
            "text": new_text,
            "label": row["label"]
        })

new_synthetic_df = pd.DataFrame(new_rows)

# append to old generated file if it exists
if os.path.exists(generated_path):
    old_generated_df = pd.read_csv(generated_path)
    all_generated_df = pd.concat([old_generated_df, new_synthetic_df], ignore_index=True)
else:
    all_generated_df = new_synthetic_df.copy()

# final = raw + all generated
final_df = pd.concat([df, all_generated_df], ignore_index=True)

all_generated_df.to_csv(generated_path, index=False)
final_df.to_csv(final_path, index=False)

print("Raw rows:", len(df))
print("New synthetic rows added this run:", len(new_synthetic_df))
print("Total generated rows:", len(all_generated_df))
print("Final rows:", len(final_df))

print("\nSample newly generated sentences:\n")
print(new_synthetic_df.head())