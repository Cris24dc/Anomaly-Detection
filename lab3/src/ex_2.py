import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA


def plot(fig, pos, X, scores, title):
    if X.shape[1] == 2:
        ax = fig.add_subplot(3, 3, pos)
        sc = ax.scatter(X[:, 0], X[:, 1], c=scores, cmap='viridis')
    else:
        ax = fig.add_subplot(3, 3, pos, projection='3d')
        sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=scores, cmap='viridis')
    fig.colorbar(sc, ax=ax)
    ax.set_title(title)


def run(X_train, X_test, filename):
    fig = plt.figure(figsize=(20, 16))

    model = IForest(contamination=0.02)
    model.fit(X_train)
    plot(fig, 1, X_test, model.decision_function(X_test), 'IForest')

    model = DIF(contamination=0.02)
    model.fit(X_train)
    plot(fig, 2, X_test, model.decision_function(X_test), 'DIF')

    model = LODA(contamination=0.02)
    model.fit(X_train)
    plot(fig, 3, X_test, model.decision_function(X_test), 'LODA')

    neurons = [[16], [64, 32], [1000, 500]]
    for i in range(3):
        model = DIF(hidden_neurons=neurons[i], contamination=0.02)
        model.fit(X_train)
        plot(fig, 4 + i, X_test, model.decision_function(X_test), f'DIF, neurons={neurons[i]}')

    bins = [3, 20, 50]
    for i in range(3):
        model = LODA(n_bins=bins[i], contamination=0.02)
        model.fit(X_train)
        plot(fig, 7 + i, X_test, model.decision_function(X_test), f'LODA, bins={bins[i]}')

    plt.tight_layout()
    plt.savefig(filename, format='pdf')


# 2D
X_train, _ = make_blobs(n_samples=[500, 500], centers=[(10, 0), (0, 10)], cluster_std=1)
X_test = np.random.uniform(-10, 20, (1000, 2))
run(X_train, X_test, './img/Ex_2_2D.pdf')

# 3D
X_train, _ = make_blobs(n_samples=[500, 500], centers=[(0, 10, 0), (10, 0, 10)], cluster_std=1)
X_test = np.random.uniform(-10, 20, (1000, 3))
run(X_train, X_test, './img/Ex_2_3D.pdf')


# IForest: foloseste taieturi paralele cu axele, asa ca pe 
# harta apar benzi orizontale si verticale prin clustere.
#
# LODA: proiectiile sunt axele, iar scorul e o suma de 
# scoruri pe fiecare axa separat, de aici benzile 
# orizontale si verticale. Cu putine bins benzile sunt late, 
# cu multe bins sunt inguste.
