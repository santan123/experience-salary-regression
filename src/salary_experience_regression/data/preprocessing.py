import pandas as pd
from sklearn.preprocessing import StandardScaler

def split_features_target(df:pd.DataFrame,target_column:str):
  X = df.drop(columns=[target_column])
  y = df[target_column]
  return X,y

def scale_features(X:pd.DataFrame):
  std_scalar = StandardScaler()
  X_scaled = std_scalar.fit_transform(X)
  return std_scalar,X_scaled