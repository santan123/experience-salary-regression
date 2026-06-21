from sklearn.linear_model import LinearRegression
import joblib
from sklearn.preprocessing import StandardScaler

def train_model(model,X_train,y_train):
  std_scaler = StandardScaler()
  X_train_scaled = std_scaler.fit_transform(X_train)
  model.fit(X_train_scaled,y_train)
  return model, std_scaler

MODEL_PATH = "models/trained/model.pkl"
def load_model():
  model,scaler = joblib.load(MODEL_PATH)
  return model,scaler