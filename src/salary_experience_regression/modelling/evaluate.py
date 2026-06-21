from sklearn.metrics import mean_absolute_error,root_mean_squared_error

def evaluate_model(model,X_test,y_test):
  y_predict = model.predict(X_test)
  mae = mean_absolute_error(y_test,y_predict)
  rmse = root_mean_squared_error(y_test,y_predict)
  return {
      "MAE":mae,
      "RMSE":rmse
  }