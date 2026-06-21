import pandas as pd
from sklearn.linear_model import LinearRegression
from salary_experience_regression.data.preprocessing import split_features_target
from salary_experience_regression.modelling.evaluate import evaluate_model
from sklearn.model_selection import train_test_split

def test_evaluate_return_metrics():
    model = LinearRegression()
    df = pd.DataFrame({
        "Experience_in_months":[10,20,30,40,50],
        "Salary_in_thousands":[100,200,300,400,500]
    })
    
    X,y = split_features_target(df,"Salary_in_thousands")
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42)

    model.fit(X_train,y_train)
    data = evaluate_model(model,X_val,y_val)

    assert "MAE" in data
    assert "RMSE" in data
    assert set(data.keys()) == {"MAE","RMSE"}
    assert isinstance(data["MAE"],float)
    assert isinstance(data["RMSE"],float)