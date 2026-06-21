from salary_experience_regression.modelling.cross_validation import cross_validation
from salary_experience_regression.data.preprocessing import split_features_target
import pandas as pd
from sklearn.linear_model import LinearRegression,Ridge,Lasso
def test_cross_validation():
    models = {
        "lin_reg":LinearRegression(),
        "ridge_reg":Ridge(),
        "lasso_reg":Lasso()
    }
    df = pd.DataFrame({
        "Experience_in_months":[10,20,30,40,50],
        "Salary_in_thousands":[100,200,300,400,500]
    })
    X,y = split_features_target(df,"Salary_in_thousands")
    data = cross_validation(models,X,y)

    assert isinstance(data,dict)
    assert len(data)>0
    assert data.keys() == models.keys()