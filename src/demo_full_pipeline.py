import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def main():
    print("\n=== FULL PIPELINE DEMO ===")

    original_df = pd.read_csv("data/processed/binary_dataset.csv")
    print("\n1. Loaded processed binary dataset")
    print("Original shape:", original_df.shape)

    target_per_class = 150
    synthetic_parts = []

    for disease, group in original_df.groupby("prognosis"):
        current_count = len(group)
        extra_needed = max(0, target_per_class - current_count)

        if extra_needed > 0:
            extra = resample(group, replace=True, n_samples=extra_needed, random_state=42)
            augmented_group = pd.concat([group, extra], ignore_index=True)
        else:
            augmented_group = group.copy()

        synthetic_parts.append(augmented_group)

    synthetic_df = pd.concat(synthetic_parts, ignore_index=True)

    print("\n2. Generated synthetic data")
    print("Synthetic shape:", synthetic_df.shape)

    def train_eval(df, label):
        X = df.drop(columns=["prognosis"])
        y = df["prognosis"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"\n3. {label} model accuracy: {acc}")

    train_eval(original_df, "Original")
    train_eval(synthetic_df, "Synthetic")

    print("\n=== PIPELINE COMPLETE ===")

if __name__ == "__main__":
    main()