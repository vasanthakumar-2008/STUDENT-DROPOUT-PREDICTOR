import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib
import os

def load_and_preprocess_data(filepath):
    """
    Loads the dataset and separates features (X) from the target (y).
    Assumes the CSV has headers. If not, you might need to add header names.
    """
    try:
        # Load the dataset
        df = pd.read_csv(filepath)
        print(f"Data loaded successfully. Shape: {df.shape}")
        
        # Check if 'Target' column exists
        if 'Target' not in df.columns:
            raise ValueError("The dataset must contain a 'Target' column.")

        # Separate features and target
        X = df.drop('Target', axis=1)
        y = df['Target']

        # Encode the target variable (Dropout, Graduate, Enrolled) into numbers
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        print(f"Classes found: {le.classes_}")
        print(f"Class distribution: {dict(zip(le.classes_, np.bincount(y_encoded)))}")

        return X, y_encoded, le

    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        return None, None, None

def train_and_save_model(X, y, label_encoder):
    """
    Trains a Random Forest Classifier and saves the model and encoder.
    """
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Initialize the model
    # You can tune hyperparameters like n_estimators, max_depth, etc.
    model = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        n_jobs=-1,
        class_weight='balanced' # Helps if classes are imbalanced
    )

    # Train the model
    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate the model
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    
    print(f"\nTraining Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    
    # Detailed report
    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    # Create 'models' directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')

    # Save the model, encoder, and feature columns
    joblib.dump(model, 'models/model.joblib')
    joblib.dump(label_encoder, 'models/label_encoder.joblib')
    joblib.dump(X.columns.tolist(), 'models/model_features.joblib')
    
    print("\nModel and artifacts saved to the 'models/' directory.")

if __name__ == "__main__":
    # Path to your dataset
    DATA_PATH = 'dataset.csv'
    
    X, y, le = load_and_preprocess_data(DATA_PATH)
    
    if X is not None:
        train_and_save_model(X, y, le)