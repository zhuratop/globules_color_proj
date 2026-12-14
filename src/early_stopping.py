"""Stop iterative training after five steps without a validation Logloss improvement."""
import numpy as np
from sklearn.metrics import log_loss

PATIENCE = 5


def fit_catboost(model, X_train, y_train, X_val, y_val):
    model.set_params(eval_metric="Logloss")
    return model.fit(X_train, y_train, eval_set=(X_val, y_val),
                     early_stopping_rounds=PATIENCE, use_best_model=True)


def fit_random_forest(model, X_train, y_train, X_val, y_val, *, history=None):
    """Grow one tree at a time and return the size of the best prefix."""
    max_trees = model.n_estimators
    model.set_params(warm_start=True)
    total = np.zeros((len(y_val), 2))
    best_loss, best_size = float("inf"), 0
    for size in range(1, max_trees + 1):
        model.set_params(n_estimators=size)
        model.fit(X_train, y_train)
        total += model.estimators_[-1].predict_proba(X_val)
        loss = log_loss(y_val, total / size, labels=model.classes_)
        if history is not None:
            history.append(float(loss))
        if loss < best_loss:
            best_loss, best_size = loss, size
        if size - best_size >= PATIENCE:
            break
    return best_size
