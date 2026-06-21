import os
import joblib

def save_model(model,scaler,filename="model.pkl"):
    sav_dir = "models/trained"
    os.makedirs(sav_dir,exist_ok=True)
    file_path = os.path.join(sav_dir,filename)
    joblib.dump((model,scaler),file_path)
    return file_path