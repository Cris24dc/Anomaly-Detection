import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

data = loadmat('./data/cardio.mat')
X = data['X']
y = data['y'].ravel()
y = 1 - 2 * y


X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.4, stratify=y)
contamination = np.mean(y_train == -1)

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('ocsvm', OneClassSVM())
])
nus = [0.01, contamination, 0.2, 0.5]
gammas = ['scale', 0.001, 0.01, 0.1, 1]
params = [
    {'ocsvm__kernel': ['linear'], 'ocsvm__nu': nus},
    {'ocsvm__kernel': ['rbf', 'poly', 'sigmoid'], 'ocsvm__gamma': gammas, 'ocsvm__nu': nus},
]


grid = GridSearchCV(pipe, params, scoring='balanced_accuracy', cv=5)
grid.fit(X_train, y_train)


ba = balanced_accuracy_score(y_test, grid.predict(X_test))
print(f"best params: {grid.best_params_}")
print(f"ba test: {ba}")


# rezultate:
# best params: {'ocsvm__gamma': 0.001, 'ocsvm__kernel': 'rbf', 'ocsvm__nu': 0.2}
# ba test: 0.8668082236029566