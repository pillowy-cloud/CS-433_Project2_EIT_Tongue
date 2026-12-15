"""Model definitions: baselines, the compared regressors and the extra attempts."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

import helpers

simplicity_order = ["Ridge", "PLS", "SVR (RBF)", "MLP", "Random Forest"]


def global_rms(x):
    """Single feature baseline: RMS of the 208 channels of each frame."""
    return np.sqrt((x ** 2).mean(axis=1, keepdims=True))


def ridge_model():
    """The common model: standardisation followed by Ridge, with its alpha grid."""
    return make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": helpers.ridge_alphas}


def compared_models(seed=helpers.seed):
    """Baselines and candidate regressors as name -> (estimator, hyper-parameter grid or None)."""
    return {
        "Dummy (mean)": (DummyRegressor(), None),
        "RMS(dV) + linear": (make_pipeline(FunctionTransformer(global_rms), LinearRegression()), None),
        "Ridge": ridge_model(),
        "PLS": (make_pipeline(StandardScaler(), PLSRegression(scale=False)),
                {"plsregression__n_components": [1, 2, 3, 5, 8, 12]}),
        "SVR (RBF)": (make_pipeline(StandardScaler(), SVR()),
                      {"svr__C": [1, 10, 100], "svr__gamma": [1e-4, 1e-3, "scale"]}),
        "Random Forest": (RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                random_state=seed), None),
                "MLP": (TransformedTargetRegressor(
                    make_pipeline(StandardScaler(), MLPRegressor(max_iter=600, random_state=seed)),
                    transformer=StandardScaler()),
                {"regressor__mlpregressor__alpha": [0.1, 1, 10, 100],
                 "regressor__mlpregressor__hidden_layer_sizes": [(32,), (64,)]}),
    }


def improvement_attempts(seed=helpers.seed):
    """Extra models tried after the main comparison, each aimed at one weakness of Ridge."""
    from xgboost import XGBRegressor  # only loaded when needed: it can crash together with torch on a Mac
    return {
        "SVR, larger grid": (make_pipeline(StandardScaler(), SVR()),
                             {"svr__C": [1, 10, 100, 1000], "svr__gamma": [3e-5, 1e-4, 3e-4, 1e-3],
                              "svr__epsilon": [0.05, 0.2, 0.5]}),
        "Channel selection + Ridge": (make_pipeline(StandardScaler(), SelectKBest(f_regression), Ridge()),
                                      {"selectkbest__k": [10, 20, 40, 80, "all"],
                                       "ridge__alpha": np.logspace(-1, 4, 6)}),
        "PCA + Ridge": (make_pipeline(StandardScaler(), PCA(random_state=seed), Ridge()),
                        {"pca__n_components": [5, 10, 20, 50, 100], "ridge__alpha": np.logspace(-1, 4, 6)}),
        "Kernel Ridge (RBF)": (make_pipeline(StandardScaler(), KernelRidge(kernel="rbf")),
                               {"kernelridge__alpha": [0.1, 1, 10], "kernelridge__gamma": [1e-4, 3e-4, 1e-3]}),
        "XGBoost": (XGBRegressor(n_estimators=500, learning_rate=0.1, subsample=0.8, tree_method="hist",
                                 n_jobs=2, random_state=seed, verbosity=0),
                    {"max_depth": [3, 6], "colsample_bytree": [0.3, 0.8]}),
    }


def recording_models(seed=helpers.seed):
    """Models compared on the continuous recordings (target = motor angle)."""
    return {
        "Ridge": ridge_model(),
        "SVR (RBF)": (make_pipeline(StandardScaler(), SVR()), {"svr__C": [100, 1000], "svr__gamma": ["scale", 1e-3]}),
        "ExtraTrees": (make_pipeline(StandardScaler(), ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3,
                                                                           random_state=seed, n_jobs=1)), None),
    }


def predict_with_averaged_training(model, grid, x, y, groups, files, k):
    """Leave-one-group-out where the training frames are replaced by means of k consecutive frames.

    The test level is still predicted frame by frame.
    """
    predictions = np.empty(len(y))
    for train, test in LeaveOneGroupOut().split(x, y, groups):
        xm, ym, gm = [], [], []
        for f in pd.unique(files[train]):
            idx = train[files[train] == f]
            for b in range(len(idx) // k):
                sel = idx[b * k:(b + 1) * k]
                xm.append(x[sel].mean(axis=0))
                ym.append(y[sel[0]])
                gm.append(groups[sel[0]])
        search = GridSearchCV(clone(model), grid, cv=LeaveOneGroupOut(), scoring="neg_mean_absolute_error", n_jobs=-1)
        fitted = search.fit(np.array(xm), np.array(ym), groups=np.array(gm)).best_estimator_
        predictions[test] = np.ravel(fitted.predict(x[test]))
    return predictions
