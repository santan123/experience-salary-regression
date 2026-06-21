from sklearn.model_selection import cross_val_score, KFold

def cross_validation(models, X, y):
    data = {}

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        scores = cross_val_score(
            model,
            X,
            y,
            scoring="neg_root_mean_squared_error",
            cv=kf
        )

        data[name] = {
            "rmse_mean": (-scores.mean()),
            "rmse_std": (scores.std())
        }

    return data
