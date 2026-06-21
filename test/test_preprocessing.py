import pandas as pd
from salary_experience_regression.data.preprocessing import split_features_target,scale_features

def test_preprocessing():
    df = pd.DataFrame({
        "Experience_in_months":[10,20,30],
        "Salary_in_thousands":[100,200,300]
    })
    X,y = split_features_target(df,"Salary_in_thousands")
    std_scaler,X_scaled = scale_features(X)


    assert X.shape[0] == y.shape[0]
    assert "Salary_in_thousands" not in X.columns
    assert X.shape[0] == X_scaled.shape[0]