import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X_train, _ = make_blobs(n_samples=500, n_features=2, centers=[(0, 0)], cluster_std=1)
X_test = np.random.uniform(-3, 3, (500, 2))

v = np.random.multivariate_normal([0, 0], np.eye(2), 5)
for j in range(5):
    v[j] = v[j] / np.linalg.norm(v[j])

proj_train = X_train @ v.T
proj_test = X_test @ v.T


bins = [5, 10, 20, 50]
fig, axs = plt.subplots(1, len(bins), figsize=(24, 5))
for i in range(len(bins)):
    probs = np.zeros((500, 5))

    for j in range(5):
        counts, edges = np.histogram(proj_train[:, j], bins=bins[i], range=(-5, 5))
        p = counts / counts.sum()
        idx = np.digitize(proj_test[:, j], edges) - 1
        probs[:, j] = p[idx]

    scores = probs.mean(axis=1)

    sc = axs[i].scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap='viridis')
    fig.colorbar(sc, ax=axs[i])
    axs[i].set_title(f'bins={bins[i]}')
    axs[i].set_xlabel('feat1')
    axs[i].set_ylabel('feat2')


plt.tight_layout()
plt.savefig('./img/Ex_1.pdf', format='pdf')
