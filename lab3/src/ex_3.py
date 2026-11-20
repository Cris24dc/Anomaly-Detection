import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.dif import DIF
from pyod.utils.utility import standardizer

data = loadmat('./data/shuttle.mat')
X = data['X']
y = data['y'].ravel()
contamination = y.mean()

ba_iforest, auc_iforest = [], []
ba_loda, auc_loda = [], []
ba_dif, auc_dif = [], []


for i in range(10):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, stratify=y)
    X_train, X_test = standardizer(X_train, X_test)

    iforest = IForest(contamination=contamination)
    iforest.fit(X_train)
    ba_iforest.append(balanced_accuracy_score(y_test, iforest.predict(X_test)))
    auc_iforest.append(roc_auc_score(y_test, iforest.decision_function(X_test)))

    loda = LODA(contamination=contamination)
    loda.fit(X_train)
    ba_loda.append(balanced_accuracy_score(y_test, loda.predict(X_test)))
    auc_loda.append(roc_auc_score(y_test, loda.decision_function(X_test)))

    dif = DIF(contamination=contamination)
    dif.fit(X_train)
    ba_dif.append(balanced_accuracy_score(y_test, dif.predict(X_test)))
    auc_dif.append(roc_auc_score(y_test, dif.decision_function(X_test)))


print(f"IForest: ba: {np.mean(ba_iforest)}, roc auc: {np.mean(auc_iforest)}")
print(f"LODA: ba: {np.mean(ba_loda)}, roc auc: {np.mean(auc_loda)}")
print(f"DIF: ba: {np.mean(ba_dif)}, roc auc: {np.mean(auc_dif)}")

# rezultate:
# IForest: ba: 0.9733710648489919, roc auc: 0.9967835601520821
# LODA: ba: 0.5857168929385821, roc auc: 0.4850657762653923
# DIF: ba: 0.8175410574354911, roc auc: 0.9683787361426516
