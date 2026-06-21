from sklearn.model_selection import train_test_split
import yaml
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from salary_experience_regression.data.loader import read_csv
from salary_experience_regression.data.preprocessing import split_features_target,scale_features
from salary_experience_regression.modelling.train import train_model
from salary_experience_regression.modelling.evaluate import evaluate_model
from salary_experience_regression.modelling.cross_validation import cross_validation
from salary_experience_regression.utils.config import load_config
from salary_experience_regression.modelling.save_model import save_model

def get_model(model_type):
    if model_type == "Linear_Regression":
        return LinearRegression()
        
def run_training_pipeline(data_path:str):
    
    # Config
    config = load_config()
    test_size = config["data"]["test_size"]
    random_state = config["data"]["random_state"]
    target = config["data"]["target"]
    model_type = config["model"]["type"]
    model = get_model(model_type)


    # Read csv
    df = read_csv(data_path)

    df = df[df[target]>0]
    # Split 
    X,y = split_features_target(df,target)

    # train-test split
    test_size = test_size
    random_state = random_state
    X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=test_size,random_state=random_state)

    # Cross validation
    scaler,X_train_scaled = scale_features(X_train)
    X_val_scaled=scaler.transform(X_val)
    models = {
        "lin_reg":LinearRegression(),
        "ridge_reg":Ridge(alpha=1,solver="cholesky"),
        "lasso_reg":Lasso(alpha=1)

    }
    score = cross_validation(models,X_train_scaled,y_train) 
    

    model_name = min(score, key=lambda m: score[m]["rmse_mean"])
    model = models[model_name]
    

    # Train

    model,scaler = train_model(model,X_train,y_train)
    save_model(model,scaler)


    # Evaluate
    model_eval = evaluate_model(model,X_val_scaled,y_val)
    print("MAE:",model_eval["MAE"])
    print("RMSE:",model_eval["RMSE"])
    return model_eval

# Run the training pipeline
if __name__ == "__main__":
    run_training_pipeline("data/raw/")
