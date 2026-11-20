import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.models.knn import KNN
from pyod.utils.utility import standardizer
from pyod.models.combination import average, maximization

data = loadmat('./data/cardio.mat')
X = data['X']
y = data['y'].ravel()
contamination = y.mean()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)
X_train, X_test = standardizer(X_train, X_test)

ks = list(range(30, 121, 10))
train_scores = np.zeros((len(X_train), len(ks)))
test_scores = np.zeros((len(X_test), len(ks)))


for i in range(len(ks)):
    k = ks[i]
    model = KNN(n_neighbors=k, contamination=contamination)
    model.fit(X_train)

    ba_train = balanced_accuracy_score(y_train, model.labels_)
    ba_test = balanced_accuracy_score(y_test, model.predict(X_test))
    print(f"k={k}: ba train: {ba_train}, ba test: {ba_test}")

    train_scores[:, i] = model.decision_scores_
    test_scores[:, i] = model.decision_function(X_test)

train_scores, test_scores = standardizer(train_scores, test_scores)


train_avg = average(train_scores)
test_avg = average(test_scores)
threshold = np.quantile(train_avg, 1 - contamination)
ba_train = balanced_accuracy_score(y_train, train_avg >= threshold)
ba_test = balanced_accuracy_score(y_test, test_avg >= threshold)
print(f"average: ba train: {ba_train}, ba test: {ba_test}")


train_max = maximization(train_scores)
test_max = maximization(test_scores)
threshold = np.quantile(train_max, 1 - contamination)
ba_train = balanced_accuracy_score(y_train, train_max >= threshold)
ba_test = balanced_accuracy_score(y_test, test_max >= threshold)
print(f"maximization: ba train: {ba_train}, ba test: {ba_test}")

# rezultate:
# k=30: ba train: 0.7117717679767471, ba test: 0.7518317451881098
# k=40: ba train: 0.7207654071359366, ba test: 0.7791275957632589
# k=50: ba train: 0.7297590462951262, ba test: 0.7706996697164117
# k=60: ba train: 0.7342558658747209, ba test: 0.7801336319805626
# k=70: ba train: 0.7432495050339105, ba test: 0.7811396681978664
# k=80: ba train: 0.7432495050339105, ba test: 0.7905736304620175
# k=90: ba train: 0.7522431441930999, ba test: 0.7905736304620175
# k=100: ba train: 0.7657336029318842, ba test: 0.7905736304620175
# k=110: ba train: 0.770230422511479, ba test: 0.7905736304620175
# k=120: ba train: 0.770230422511479, ba test: 0.7905736304620175
# average: ba train: 0.7432495050339105, ba test: 0.7811396681978664
# maximization: ba train: 0.7522431441930999, ba test: 0.7905736304620175
