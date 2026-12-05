from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pyod.utils.utility import standardizer

data = loadmat('./data/shuttle.mat')
X = data['X']
y = data['y'].ravel()
contamination = y.mean()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, stratify=y)
X_train, X_test = standardizer(X_train, X_test)


ocsvm = OCSVM(contamination=contamination)
ocsvm.fit(X_train)
ba = balanced_accuracy_score(y_test, ocsvm.predict(X_test))
auc = roc_auc_score(y_test, ocsvm.decision_function(X_test))

print(f"OCSVM: ba: {ba}, roc auc: {auc}")


for h in [[64, 32], [32, 16], [128, 64, 32], [16, 8]]:
    model = DeepSVDD(n_features=X.shape[1], hidden_neurons=h, contamination=contamination, verbose=0)
    model.fit(X_train)
    ba = balanced_accuracy_score(y_test, model.predict(X_test))
    auc = roc_auc_score(y_test, model.decision_function(X_test))
    print(f"DeepSVDD {h}: ba: {ba}, roc auc: {auc}")


# rezultate:
# OCSVM: ba: 0.9731012558605343, roc auc: 0.9908618114681135
# DeepSVDD [64, 32]: ba: 0.5131310421104989, roc auc: 0.5012549560884046
# DeepSVDD [32, 16]: ba: 0.5030331540864912, roc auc: 0.4737496335994936
# DeepSVDD [128, 64, 32]: ba: 0.4878727303780973, roc auc: 0.39233073146083397
# DeepSVDD [16, 8]: ba: 0.5162192874425839, roc auc: 0.5290331738743671