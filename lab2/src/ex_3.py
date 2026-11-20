import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from pyod.models.knn import KNN
from pyod.models.lof import LOF

X, _ = make_blobs(
    n_samples=[200, 100],
    centers=[(-10, -10), (10, 10)],
    cluster_std=[2, 6],
    n_features=2
)


def plot(ax, X, y, title):
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c='yellowgreen', label='Inliers')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c='coral', label='Outliers')
    ax.set_title(title)
    ax.set_xlabel('feat1')
    ax.set_ylabel('feat2')
    ax.legend()


ks = [5, 20, 50, 150]
fig, axs = plt.subplots(len(ks), 2, figsize=(12, 24))

for i in range(len(ks)):
    k = ks[i]

    knn = KNN(n_neighbors=k, contamination=0.07)
    knn.fit(X)

    lof = LOF(n_neighbors=k, contamination=0.07)
    lof.fit(X)

    plot(axs[i, 0], X, knn.labels_, f'KNN, k={k}')
    plot(axs[i, 1], X, lof.labels_, f'LOF, k={k}')


plt.tight_layout()
plt.savefig('./img/Ex_3.pdf', format='pdf')
