import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


def train_and_evaluate(df, label):

    X = df.drop(columns=["prognosis"])
    y = df["prognosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)

    print("\n====================")
    print(label)
    print("====================")
    print("Accuracy:", acc)
    print(classification_report(y_test, preds))

    return acc


def main():

    original_df = pd.read_csv("data/processed/binary_dataset.csv")
    synthetic_df = pd.read_csv("data/synthetic/synthetic_dataset.csv")

    original_acc = train_and_evaluate(original_df, "Original Dataset")

    synthetic_acc = train_and_evaluate(synthetic_df, "Synthetic Dataset")

    results = pd.DataFrame({
        "dataset": ["Original", "Synthetic"],
        "accuracy": [original_acc, synthetic_acc]
    })

    results.to_csv("outputs/reports/model_results.csv", index=False)

    print("\nSaved results → outputs/reports/model_results.csv")


if __name__ == "__main__":
    main()