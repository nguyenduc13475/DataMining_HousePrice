"""Separate pre-sale Ridge experiment; calibration never enters fitting or tuning."""
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.protocol import holdout_indices, make_cv
from src.evaluation import metrics

NUM = ["gr_liv_area", "overall_qual", "bedroom_abvgr", "full_bath", "year_built"]
CAT = ["neighborhood"]
FEATURES = NUM + CAT

def radius(residuals, alpha=.05):
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or (r < 0).any() or not 0 < alpha < 1:
        raise ValueError("Invalid calibration scores or alpha")
    k = math.ceil((len(r) + 1) * (1-alpha))
    if k > len(r):
        raise ValueError("Too few calibration samples")
    return float(np.partition(r, k-1)[k-1])

def bounds(pred, q):
    pred = np.maximum(0, np.asarray(pred, dtype=float))
    return np.maximum(0, pred-q), pred+q

def fit_demo(X, y):
    dev, test = holdout_indices(len(y))
    fit, cal = train_test_split(dev, test_size=.2, random_state=2026)
    pre = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])
    model = TransformedTargetRegressor(regressor=Pipeline([("pre", pre), ("ridge", Ridge())]),
                                      func=np.log1p, inverse_func=np.expm1, check_inverse=False)
    search = GridSearchCV(model, {"regressor__ridge__alpha": np.logspace(-4, 4, 17)},
                          scoring="neg_mean_absolute_error", cv=make_cv(), n_jobs=1)
    search.fit(X.iloc[fit][FEATURES], y.iloc[fit])
    model = search.best_estimator_
    cal_pred = np.maximum(0, model.predict(X.iloc[cal][FEATURES]))
    q = radius(np.abs(y.iloc[cal].to_numpy()-cal_pred))
    pred = np.maximum(0, model.predict(X.iloc[test][FEATURES]))
    lo, hi = bounds(pred, q)
    truth = y.iloc[test].to_numpy()
    info = {**metrics(truth,pred), "coverage": float(np.mean((truth>=lo)&(truth<=hi))),
            "mean_width": float(np.mean(hi-lo)), "q": q, "alpha": float(search.best_params_["regressor__ridge__alpha"]),
            "n_fit": len(fit), "n_cal": len(cal), "n_test": len(test), "cv_mae": float(-search.best_score_)}
    return model, info, X.iloc[fit][FEATURES].copy()

def explain(model, values):
    pipe = model.regressor_
    pre = pipe.named_steps["pre"]
    z = pre.transform(values[FEATURES])[0]
    ridge = pipe.named_steps["ridge"]
    return pd.DataFrame({"Feature": pre.get_feature_names_out(), "Contribution": z*ridge.coef_})
