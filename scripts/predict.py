from salary_experience_regression.modelling.train import load_model
import joblib
import pandas as pd
MODEL_PATH = "models/trained/model.pkl"
def predict(exp_months):  
    model,scaler = joblib.load(MODEL_PATH)
    # Turn from 1 to 2 dimensions
    X = pd.DataFrame({
        "exp(in months)":[exp_months]
    })
    X_scaled = scaler.transform(X) 
    return model.predict(X_scaled)[0]

if __name__ == "__main__":
    exp = float(input("Enter experience in months:")) 
    print("Prediction:",predict(exp))
