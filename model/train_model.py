import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import pickle


"""
Run this script separately whenever you want to retrain the model:
 
    python -m model.train
 
It reads ASL_data.csv, trains a Random Forest, prints accuracy,
and saves the model to assets/asl_model.pkl.
"""

CSV_PATH = "data/ASL_data.csv"
MODEL_PATH = "assets/asl_model.pkl"

def train():
    # Load dataset
    df = pd.read_csv(CSV_PATH)
    print(f"Dataset size: {len(df)} samples")
    print(f"Classes: {df['Label'].unique()}")

    X = df.drop(columns=["Label"])
    y = df["Label"]

    # Split into training and testing 
    #80% training, 20% testing
    #random_state=42 ensures reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Evaluate
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.2%}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # Save model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(rf, f)
    print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()