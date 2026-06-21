import pandas as pd
from sklearn.linear_model import LinearRegression
from salary_experience_regression.modelling.train import train_model
from salary_experience_regression.data.preprocessing import split_features_target
from sklearn.model_selection import train_test_split
def test_train_return_model():
    df = pd.DataFrame({
        "Experience_in_months":[10,20,30,40,50],
        "Salary_in_thousands":[100,200,300,400,500]
    })
    X,y = split_features_target(df,"Salary_in_thousands")
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42)
    model = LinearRegression()
    model,scaler = train_model(model,X_train,y_train)

    assert isinstance(model,LinearRegression)