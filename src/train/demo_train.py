import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def main():
    df = pd.read_csv("data/processed/binary_dataset.csv")

    X = df.drop(columns=["prognosis"])
    y = df["prognosis"]

    print("\n=== MODEL TRAINING DEMO ===")
    print("Dataset shape:", df.shape)
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nTrain set:", X_train.shape)
    print("Test set:", X_test.shape)

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    print("\nTraining Random Forest model...")
    model.fit(X_train, y_train)

    print("Training complete.")

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print("\nAccuracy:", acc)
    print("\nSample predictions:")
    for i in range(5):
        print(f"Actual: {y_test.iloc[i]} | Predicted: {preds[i]}")

if __name__ == "__main__":
    main()