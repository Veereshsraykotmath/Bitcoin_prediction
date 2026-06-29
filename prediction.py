
import pandas as pd
import numpy as np 
from sklearn.feature_selection import SelectKBest,mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import os

try:

    from category_encoders import TargetEncoder
except ImportError:
    TargetEncoder=None
    print("Warning : Category_enocders not found")


def main():

    print("Loading  the datasets")
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bitcoin_price_Training - Training.csv')


    if not os.path.exists(file_path):
        print(f"Error:cannot find the {file_path}")
        return
    
    df=pd.read_csv(file_path)
    print(f"Dataset is loaded successfully Rows:{df.shape[0]},Features:{df.shape[1]}\n")

    #Handling the missin Data
    #Artificially create a missing data
    # ---------- Handling missing data ----------
    # Artificially create missing data for demo purposes
    df.loc[0:25, 'H'] = np.nan

    # Only impute if there is at least one observed value in 'H'
    if df['H'].notnull().any():
        imputer = SimpleImputer(strategy='median')
        df['H'] = imputer.fit_transform(df[['H']])
        print(f"Imputation complete – 'Hits' (H) now has {df['H'].isnull().sum()} null values")
    else:
        print("Column 'H' contains no observed values – skipping imputation.")


    # ---------- Feature engineering ----------
    # Replace the non‑existent 'R' column with a numeric column that exists (e.g., 'Close')
    df['LogClose'] = np.log1p(pd.to_numeric(df['Close'], errors='coerce'))
    print(f"Log Transformation applied – new skewness: {df['LogClose'].skew():.2f}")

    # ---------- Feature selection ----------
    # Use numeric columns that actually exist in the dataset
    features_to_test = ['Open', 'High', 'Low']
    X_features = df[features_to_test].apply(pd.to_numeric, errors='coerce')
    y_target = pd.to_numeric(df['Close'], errors='coerce')

    # Drop rows with any NaN values in features or target
    mask = X_features.notnull().all(axis=1) & y_target.notnull()
    X_clean = X_features[mask]
    y_clean = y_target[mask]

    # Select the best two features
    selector = SelectKBest(score_func=mutual_info_regression, k=2)
    selector.fit(X_clean, y_clean)
    best_features = X_clean.columns[selector.get_support()].tolist()
    print("Selected features:", best_features)

    # Prepare data for modeling
    X = X_clean[best_features]
    y = y_clean

    # Train‑test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Training data size: {X_train.shape}")
    print(f"Testing data size : {X_test.shape}")

    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict and evaluate
    predictions = model.predict(X_test)
    print("Predictions:", predictions)
    actual_vals = y_test.head(5).values
    for i in range(min(5, len(predictions))):
        pred_rounded = round(predictions[i])
        diff = abs(actual_vals[i] - pred_rounded)
        print(f"Model guessed: {pred_rounded}, actual: {actual_vals[i]}, diff: {diff}")
    # comparing model predictions to the actual real answer

    actual_wins=y_test.head(3).values
    predicted_wins=predictions[:3]

    for i in range(3):
        predicted=round(predicted_wins[i])
        actual=actual_wins[i]
        difference=abs(actual-predicted)

        print(f"Model Gussed:{predicted}")
        print(f"Real Answer:{actual}")
        print(f"Differences:{difference}")

if __name__=='__main__':
    main()




