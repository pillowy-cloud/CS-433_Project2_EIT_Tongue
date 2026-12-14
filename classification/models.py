"""Model definitions: the compared classifiers, their grids and the final model.

No import of helpers here, so that ../run.py can import this file as `classification.models`.
"""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Used by the one-standard-error rule: among the models close enough to the best one, keep the first.
simplicity_order = ["LDA", "Logistic regression", "Linear SVM", "k-NN", "RBF SVM", "MLP", "Random Forest"]


def scaled(clf):
    """Standardisation (fitted on the training frames only) followed by the classifier."""
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def compared_models(seed=0):
    """Baseline and candidate classifiers as name -> (pipeline, hyper-parameter grid or None)."""
    return {
        "Dummy (most frequent)": (scaled(DummyClassifier(strategy="most_frequent")), None),
        "LDA": (scaled(LinearDiscriminantAnalysis(solver="lsqr")),
                {"clf__shrinkage": ["auto", 0.01, 0.1, 0.5]}),
        "Logistic regression": (scaled(LogisticRegression(max_iter=5000)),
                                {"clf__C": [0.001, 0.01, 0.1, 1, 10]}),
        "Linear SVM": (scaled(SVC(kernel="linear")),
                       {"clf__C": [0.001, 0.01, 0.1, 1]}),
        "k-NN": (scaled(KNeighborsClassifier()),
                 {"clf__n_neighbors": [1, 5, 15, 31], "clf__weights": ["uniform", "distance"]}),
        "RBF SVM": (scaled(SVC(kernel="rbf")),
                    {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3, 1e-4]}),
        "MLP": (scaled(MLPClassifier(max_iter=2000, random_state=seed)),
                {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-3, 1e-1, 1]}),
        "Random Forest": (scaled(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
                          {"clf__max_features": ["sqrt", 0.3], "clf__min_samples_leaf": [1, 5]}),
    }


def with_params(name, params, seed=0):
    """Model `name` with tuned hyper-parameters (as stored in best_params.json)."""
    model, _ = compared_models(seed)[name]
    return model.set_params(**params)


def final_model():
    """Final model: standardisation + LDA with Ledoit-Wolf shrinkage (chosen in compare_models.py)."""
    return scaled(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
