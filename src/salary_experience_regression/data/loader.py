import os
import pandas as pd


# Read csv
def read_csv(path : str)->dict:
  data = {}
  for root,dirs,files in os.walk(path):
    for file in files:
      filename,ext = os.path.splitext(file)
      if ext == ".csv":
        return pd.read_csv(os.path.join(root,file))
  raise FileNotFoundError("No CSV file found")