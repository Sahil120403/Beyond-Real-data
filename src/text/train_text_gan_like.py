import random
import pandas as pd
from collections import defaultdict
import os

os.makedirs("data/text/synthetic", exist_ok=True)

df = pd.read_csv("data/text/raw/odia_text.csv")

sentences = df["text"].dropna().tolist()

# Build Markov Chain
model = defaultdict(list)

for sentence in sentences:
    words = sentence.split()
    for i in range(len(words) - 1):
        model[words[i]].append(words[i + 1])

# Generate sentence
def generate_sentence(length=10):
    word = random.choice(list(model.keys()))
    result = [word]

    for _ in range(length):
        next_words = model.get(word, list(model.keys()))
        word = random.choice(next_words)
        result.append(word)

    return " ".join(result)

# Generate dataset
generated_texts = [generate_sentence() for _ in range(200)]

output_path = "data/text/synthetic/odia_gan_like_generated.csv"

if os.path.exists(output_path):
    old_df = pd.read_csv(output_path)
    new_df = pd.DataFrame({"text": generated_texts})
    final_df = pd.concat([old_df, new_df], ignore_index=True)
else:
    final_df = pd.DataFrame({"text": generated_texts})

final_df.to_csv(output_path, index=False)

print("Generated rows this run:", len(generated_texts))
print("Total rows:", len(final_df))