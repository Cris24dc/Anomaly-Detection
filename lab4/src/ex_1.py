import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def plot(fig, pos, X, y, title):
    ax = fig.add_subplot(2, 2, pos, projection='3d')
    ax.scatter(X[y == 0, 0], X[y == 0, 1], X[y == 0, 2], c='yellowgreen', label='Inliers')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='coral', label='Outliers')
    ax.set_title(title)
    ax.legend()


def run(model, name):
    model.fit(X_train)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)

    ba = balanced_accuracy_score(y_test, y_test_pred)
    auc = roc_auc_score(y_test, model.decision_function(X_test))
    print(f"{name}: ba: {ba}, roc auc: {auc}")

    fig = plt.figure(figsize=(12, 10))
    plot(fig, 1, X_train, y_train, 'Train truth')
    plot(fig, 2, X_train, y_train_pred, f'Train predicted, {name}')
    plot(fig, 3, X_test, y_test, 'Test truth')
    plot(fig, 4, X_test, y_test_pred, f'Test predicted, {name}')
    plt.tight_layout()
    plt.savefig(f'./img/Ex_1_{name}.pdf', format='pdf')


X_train, X_test, y_train, y_test = generate_data(
    n_train=300,
    n_test=200,
    n_features=3,
    contamination=0.15
)

run(OCSVM(kernel='linear', contamination=0.15), 'OCSVM_linear')
run(OCSVM(kernel='rbf', contamination=0.15), 'OCSVM_rbf')
run(DeepSVDD(n_features=3, contamination=0.15, verbose=0), 'DeepSVDD')