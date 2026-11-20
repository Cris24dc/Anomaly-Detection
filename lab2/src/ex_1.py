import numpy as np
import matplotlib.pyplot as plt

n = 75
mus = [0, 5]
sigma2s = [0.5, 2, 8]
names = ['Regular', 'High var x', 'High var y', 'High var x and y']
colors = ['yellowgreen', 'coral', 'cornflowerblue', 'orchid']


def lev_scores(X):
    X = np.column_stack((X, np.ones(len(X))))
    H = X @ np.linalg.inv(X.T @ X) @ X.T
    return np.diag(H)


def gen_data(w, b, mu, sigma2):
    d = len(w)
    sigma = np.sqrt(sigma2)

    X = np.vstack((
        np.random.normal(0, 1, (n, d)),
        np.random.normal(0, 4, (n, d)),
        np.random.normal(0, 1, (n, d)),
        np.random.normal(0, 4, (n, d)),
    ))
    eps = np.concatenate((
        np.random.normal(mu, sigma, n),
        np.random.normal(mu, sigma, n),
        np.random.normal(mu, 4 * sigma, n),
        np.random.normal(mu, 4 * sigma, n),
    ))

    y = X @ w + b + eps
    return X, y


# 1D
w = np.random.uniform(-3, 3, 1)
b = np.random.uniform(-3, 3)
k = 1

fig = plt.figure(figsize=(18, 10))
for mu in mus:
    for sigma2 in sigma2s:
        X, y = gen_data(w, b, mu, sigma2)
        lev = lev_scores(X)
        top = np.argsort(lev)[-8:]

        ax = fig.add_subplot(len(mus), len(sigma2s), k)
        for g in range(4):
            ax.scatter(X[g*n:(g+1)*n, 0], y[g*n:(g+1)*n], c=colors[g], label=names[g])
        ax.scatter(X[top, 0], y[top], s=150, facecolors='none', edgecolors='black', label='Top leverage')
        ax.set_title(f'mu={mu}, sigma^2={sigma2}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        k += 1

ax.legend()
plt.tight_layout()
plt.savefig('./img/Ex_1_1D.pdf', format='pdf')


# 2D
w = np.random.uniform(-3, 3, 2)
b = np.random.uniform(-3, 3)
k = 1

fig = plt.figure(figsize=(18, 10))
for mu in mus:
    for sigma2 in sigma2s:
        X, y = gen_data(w, b, mu, sigma2)
        lev = lev_scores(X)
        top = np.argsort(lev)[-8:]

        ax = fig.add_subplot(len(mus), len(sigma2s), k, projection='3d')
        for g in range(4):
            ax.scatter(X[g*n:(g+1)*n, 0], X[g*n:(g+1)*n, 1], y[g*n:(g+1)*n], c=colors[g], label=names[g])
        ax.scatter(X[top, 0], X[top, 1], y[top], s=150, facecolors='none', edgecolors='black', label='Top leverage')
        ax.set_title(f'mu={mu}, sigma^2={sigma2}')
        ax.set_xlabel('x1')
        ax.set_ylabel('x2')
        ax.set_zlabel('y')
        k += 1

ax.legend()
plt.tight_layout()
plt.savefig('./img/Ex_1_2D.pdf', format='pdf')
