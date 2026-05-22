import os
from pathlib import Path

def count_images(folder):
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    p = Path(folder)
    if not p.exists():
        return 0, []

    files = [f.name for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts]
    return len(files), files

def main():
    raw_count, raw_files = count_images("data/images/raw")
    syn_count, syn_files = count_images("data/images/synthetic")

    print("\n=== IMAGE DATASET INFO ===")
    print("Raw images:", raw_count)
    print("Synthetic images:", syn_count)

    print("\nSample raw images:")
    for f in raw_files[:5]:
        print("-", f)

    print("\nSample synthetic images:")
    for f in syn_files[:5]:
        print("-", f)

if __name__ == "__main__":
    main()