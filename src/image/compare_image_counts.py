from pathlib import Path

def count_images(folder):
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    p = Path(folder)

    if not p.exists():
        return 0

    return sum(1 for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts)

def main():
    raw_count = count_images("data/images/raw")
    synthetic_count = count_images("data/images/synthetic")

    print("\n=== IMAGE COUNT COMPARISON ===")
    print("Raw images:", raw_count)
    print("Synthetic images:", synthetic_count)
    print("Images added:", synthetic_count)

if __name__ == "__main__":
    main()