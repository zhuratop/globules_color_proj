"""Factories and validation stopping from the existing model studies."""

from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from .early_stopping import PATIENCE, fit_catboost, fit_random_forest


def search_params(trial, family):
    real, integer, choice = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    if family.startswith("xgb_"):
        params = dict(learning_rate=real("learning_rate", .007, .23, log=True),
                      min_child_weight=real("min_child_weight", .3, 15, log=True),
                      subsample=real("subsample", .55, 1.), colsample_bytree=real("colsample_bytree", .35, 1.),
                      reg_alpha=real("reg_alpha", 1e-5, 10., log=True),
                      reg_lambda=real("reg_lambda", .05, 60, log=True), gamma=real("gamma", 0., 2.))
        if family == "xgb_depthwise":
            params["max_depth"] = integer("max_depth", 2, 7)
        else:
            params["max_leaves"] = integer("max_leaves", 4, 24, step=2)
        return params
    if family == "catboost_tpe":
        return dict(depth=integer("depth", 3, 7), learning_rate=real("learning_rate", .006, .18, log=True),
                    l2_leaf_reg=real("l2_leaf_reg", .4, 40., log=True), rsm=real("rsm", .4, 1.),
                    random_strength=real("random_strength", .025, 4., log=True),
                    bagging_temperature=real("bagging_temperature", 0., 2.5))
    if family in ("random_forest", "extra_trees"):
        bootstrap = choice("bootstrap", [False, True])
        params = dict(max_depth=choice("max_depth", [3, 5, 8, 12, None]),
                      min_samples_leaf=integer("min_samples_leaf", 1, 18, log=True),
                      max_features=real("max_features", .08, .85), bootstrap=bootstrap,
                      criterion=choice("criterion", ["gini", "entropy"]))
        if bootstrap:
            params["max_samples"] = real("max_samples", .6, 1.)
        return params
    params = dict(C=real("C", .003, 100., log=True),
                  feature_set=choice("feature_set", ["stats", "all"]))
    if family == "svm_rbf":
        params["gamma"] = real("gamma", .0003, .2, log=True)
    else:
        params["l1_ratio"] = real("l1_ratio", 0., .9)
    return params


def make_model(family, params, trees, seed, jobs, stats, early=False):
    params = dict(params)
    if family.startswith("xgb_"):
        policy = family.removeprefix("xgb_")
        params.setdefault("max_bin", 128)
        if policy == "lossguide":
            params["max_depth"] = 0
        return XGBClassifier(**params, grow_policy=policy, n_estimators=trees,
                             tree_method="hist", eval_metric="logloss",
                             objective="binary:logistic", random_state=seed, n_jobs=jobs,
                             early_stopping_rounds=PATIENCE if early else None)
    if family == "catboost_tpe":
        return CatBoostClassifier(**params, iterations=trees, bootstrap_type="Bayesian",
                                  random_seed=seed, thread_count=jobs, verbose=False, allow_writing_files=False)
    if family in ("random_forest", "extra_trees"):
        cls = RandomForestClassifier if family == "random_forest" else ExtraTreesClassifier
        return cls(**params, n_estimators=trees, random_state=seed, n_jobs=1)
    columns = stats if params.pop("feature_set") == "stats" else slice(0, None)
    if family == "svm_rbf":
        classifier = SVC(**params, probability=True, random_state=seed)
    else:
        classifier = LogisticRegression(**params, penalty="elasticnet", solver="saga",
                                        random_state=seed, max_iter=12000, tol=.002)
    return make_pipeline(ColumnTransformer([("features", "passthrough", columns)]), StandardScaler(), classifier)


def fit_classical(family, params, X, y, train, val, seed, jobs, stats, *, max_trees=None):
    trees = max_trees if max_trees is not None else (
        420 if family.startswith("xgb_") else (500 if family == "catboost_tpe" else 160))
    model = make_model(family, params, trees, seed, jobs, stats, early=True)
    if family.startswith("xgb_"):
        model.fit(X[train], y[train], eval_set=[(X[val], y[val])], verbose=False)
        trees = model.best_iteration + 1
    elif family == "catboost_tpe":
        fit_catboost(model, X[train], y[train], X[val], y[val])
        trees = model.tree_count_
    elif family in ("random_forest", "extra_trees"):
        trees = fit_random_forest(model, X[train], y[train], X[val], y[val])
        model.estimators_ = model.estimators_[:trees]
        model.set_params(n_estimators=trees, warm_start=False)
    else:
        model.fit(X[train], y[train])
        trees = None
    return model, trees
