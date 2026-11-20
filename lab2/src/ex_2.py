import matplotlib.pyplot as plt
from pyod.utils.data import generate_data_clusters
from pyod.models.knn import KNN
from sklearn.metrics import balanced_accuracy_score


X_train, X_test, y_train, y_test = generate_data_clusters(
    n_train=400,
    n_test=200,
    n_clusters=2,
    n_features=2,
    contamination=0.1
)


def plot(ax, X, y, title):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c='yellowgreen', label='Inliers')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c='coral', label='Outliers')
    ax.set_title(title)
    ax.set_xlabel('feat1')
    ax.set_ylabel('feat2')
    ax.legend()


ks = [1, 5, 20, 50]
fig, axs = plt.subplots(len(ks), 4, figsize=(20, 20))

for i in range(len(ks)):
    k = ks[i]
    model = KNN(n_neighbors=k, contamination=0.1)
    model.fit(X_train)

    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)

    ba_train = balanced_accuracy_score(y_train, y_train_pred)
    ba_test = balanced_accuracy_score(y_test, y_test_pred)
    print(f"k={k}: ba train: {ba_train}, ba test: {ba_test}")

    plot(axs[i, 0], X_train, y_train, 'Train truth')
    plot(axs[i, 1], X_train, y_train_pred, f'Train predicted, k={k}')
    plot(axs[i, 2], X_test, y_test, 'Test truth')
    plot(axs[i, 3], X_test, y_test_pred, f'Test predicted, k={k}')


plt.tight_layout()
plt.savefig('./img/Ex_2.pdf', format='pdf')

# pentru k mic, outlierii care formeaza grupuri mici au ca vecini alti outlieri
# din acelasi grup, deci distanta pana la al k-lea vecin e mica si nu sunt
# detectati. Cand k depaseste marimea grupului, al k-lea vecin e departe,
# distanta creste si grupul e detectat, iar BA creste
