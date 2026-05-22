import os
import random
import pandas as pd

os.makedirs("data/text/synthetic", exist_ok=True)

raw_path = "data/text/raw/odia_text.csv"
generated_path = "data/text/synthetic/odia_diffusion_inspired_only.csv"
final_path = "data/text/synthetic/odia_diffusion_inspired_augmented.csv"

df = pd.read_csv(raw_path)

def add_noise(text, drop_prob=0.15, swap_prob=0.25):
    words = text.split()
    if len(words) < 2:
        return text

    kept = []
    for w in words:
        if random.random() > drop_prob:
            kept.append(w)

    if len(kept) < 2:
        kept = words[:]

    words = kept

    if len(words) >= 2 and random.random() < swap_prob:
        i, j = random.sample(range(len(words)), 2)
        words[i], words[j] = words[j], words[i]

    return " ".join(words)

def denoise_like_step(noisy_text):
    words = noisy_text.split()
    repaired = []
    for w in words:
        if not repaired or repaired[-1] != w:
            repaired.append(w)
    return " ".join(repaired)

new_rows = []

for _, row in df.iterrows():
    for _ in range(12):
        noisy = add_noise(row["text"])
        denoised = denoise_like_step(noisy)
        new_rows.append({
            "text": denoised,
            "label": row["label"]
        })

new_synthetic_df = pd.DataFrame(new_rows)

# append to old generated file if it exists
if os.path.exists(generated_path):
    old_generated_df = pd.read_csv(generated_path)
    all_generated_df = pd.concat([old_generated_df, new_synthetic_df], ignore_index=True)
else:
    all_generated_df = new_synthetic_df.copy()

final_df = pd.concat([df, all_generated_df], ignore_index=True)

all_generated_df.to_csv(generated_path, index=False)
final_df.to_csv(final_path, index=False)

print("Raw rows:", len(df))
print("New diffusion-inspired rows added this run:", len(new_synthetic_df))
print("Total diffusion-inspired rows:", len(all_generated_df))
print("Final rows:", len(final_df))

print("\nSample newly generated diffusion-inspired text:\n")
print(new_synthetic_df.head())