from salary_experience_regression.modelling.save_model import save_model
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def test_save_model_return_file_path():
    scaler = StandardScaler()
    model = LinearRegression()
    file_path = save_model(model,scaler)

    assert file_path == "models/trained/model.pkl"

