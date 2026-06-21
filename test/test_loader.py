import pandas as pd
from salary_experience_regression.data.loader import read_csv

def test_read_csv_return_data(tmp_path):
   path = tmp_path/"test.csv"
   df = pd.DataFrame({
      "Experience_of_Employee_in_Months":[10,20,30],
      "salary_in_thousand":[100,200,300]
   })
   df.to_csv(path,index=False)

#    Testing the read_csv
   data = read_csv(tmp_path)

#  assertion
   assert isinstance(data,pd.DataFrame)
   assert "Experience_of_Employee_in_Months" in data.columns
   assert "salary_in_thousand" in data.columns