import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def train_model(df, label):
    X = df["text"]
    y = df["label"]

    vectorizer = CountVectorizer()
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"\n=== {label} ===")
    print("Accuracy:", acc)
    print(classification_report(y_test, preds))

    return acc

def main():
    raw_df = pd.read_csv("data/text/raw/odia_text.csv")
    aug_df = pd.read_csv("data/text/synthetic/odia_augmented_dataset.csv")

    raw_acc = train_model(raw_df, "RAW ODIA TEXT")
    aug_acc = train_model(aug_df, "AUGMENTED ODIA TEXT")

    results = pd.DataFrame({
        "dataset": ["Raw Odia", "Augmented Odia"],
        "accuracy": [raw_acc, aug_acc]
    })

    results.to_csv("outputs/reports/odia_model_results.csv", index=False)
    print("\nSaved: outputs/reports/odia_model_results.csv")

if __name__ == "__main__":
    main()