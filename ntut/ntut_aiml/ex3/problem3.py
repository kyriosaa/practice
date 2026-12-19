# problem 3

from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "ex_q" / "EM_trn.csv"
TEST_FILE = HERE / "ex_q" / "EM_tst.csv"
RESULT_FILE = HERE / "submit" / "result3.csv"
LOGLIK_FILE = HERE / "submit" / "plt3_em_loglik.png"
CLUSTER_FILE = HERE / "submit" / "plt3_em_clusters.png"
K = 8
MAX_ITER = 1000
TOL = 1e-6
CHECK_RUNS = 50


def show(a, form="{:.4f}"):
    return np.array2string(np.asarray(a), formatter={"float_kind": form.format}, max_line_width=200)

def kmeans(X, C):
    C = C.copy()
    labels, it = None, 0
    for it in range(1, MAX_ITER + 1):
        d = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new = np.argmin(d, axis=1)
        moved = len(X) if labels is None else int(np.sum(new != labels))
        for k in range(K):
            if np.any(new == k):
                C[k] = X[new == k].mean(axis=0)
        labels = new
        if it > 1 and moved == 0:
            break
    return C, labels, it

def start_from(X, C, labels):
    priors = np.bincount(labels, minlength=K) / len(X)
    covs = np.array([np.cov(X[labels == k].T, bias=True) for k in range(K)])
    return priors, C.copy(), covs

def log_gaussian(X, m, S):
    L = np.linalg.cholesky(S)
    z = np.linalg.solve(L, (X - m).T)
    return -0.5 * np.sum(z ** 2, axis=0) - np.sum(np.log(np.diag(L))) - 0.5 * X.shape[1] * np.log(2 * np.pi)

def log_joint(X, priors, means, covs):
    return np.column_stack([np.log(priors[i]) + log_gaussian(X, means[i], covs[i]) for i in range(K)])

def e_step(X, priors, means, covs):
    G = log_joint(X, priors, means, covs)
    top = G.max(axis=1, keepdims=True)
    loglik = float(np.sum(top[:, 0] + np.log(np.sum(np.exp(G - top), axis=1))))
    H = np.exp(G - top)
    return H / H.sum(axis=1, keepdims=True), loglik

def m_step(X, H):
    Nk = H.sum(axis=0)
    means = H.T @ X / Nk[:, None]
    covs = np.array([(H[:, i] * (X - means[i]).T) @ (X - means[i]) / Nk[i] for i in range(K)])
    return Nk / len(X), means, covs

def em(X, priors, means, covs):
    log = []
    H, loglik = e_step(X, priors, means, covs)
    for it in range(1, MAX_ITER + 1):
        old = means
        priors, means, covs = m_step(X, H)
        H, new = e_step(X, priors, means, covs)
        log.append((it, new, new - loglik, np.bincount(H.argmax(axis=1), minlength=K),
            float(np.max(np.linalg.norm(means - old, axis=1)))))
        if new - loglik < TOL:
            break
        loglik = new
    return priors, means, covs, H, log

def random_starts(X, runs, seed=0):
    rng = np.random.default_rng(seed)
    results, failed = [], 0
    for _ in range(runs):
        C, labels, _ = kmeans(X, X[rng.choice(len(X), K, replace=False)])
        try:
            results.append(em(X, *start_from(X, C, labels))[4][-1][1])
        except np.linalg.LinAlgError:
            failed += 1
    return np.array(results), failed

def diagonal_view(X):
    u = np.ones(X.shape[1]) / np.sqrt(X.shape[1])
    along = X @ u
    return along / np.sqrt(X.shape[1]), np.linalg.norm(X - np.outer(along, u), axis=1)

def plot_loglik(log, path):
    plt.figure(figsize=(8, 5))
    plt.plot([row[0] for row in log], [row[1] for row in log], "o-", markersize=3)
    plt.xlabel("EM iteration")
    plt.ylabel("log-likelihood")
    plt.title("EM log-likelihood (EM_trn.csv)")
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_clusters(X, r, samples, path):
    a, d = diagonal_view(X)
    plt.figure(figsize=(9, 6))
    for c in range(1, K + 1):
        plt.scatter(a[r == c], d[r == c], s=4, label=f"cluster {c}")
    plt.scatter(a[:samples], d[:samples], s=60, c="k", marker="x")
    for t in range(samples):
        near = np.any(np.hypot(a[t + 1:samples] - a[t], d[t + 1:samples] - d[t]) < 5)
        plt.annotate(f"sample {t + 1}", (a[t], d[t]), xytext=(6, -12) if near else (6, 6), textcoords="offset points", fontsize=8)
    plt.xlabel("mean of the 12 features (position along (1, 1, ..., 1))")
    plt.ylabel("distance from the line (1, 1, ..., 1)")
    plt.title("EM clusters of EM_trn.csv")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=3)
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    raw = np.genfromtxt(TRAIN_FILE, delimiter=",")
    X, given = raw[:, :-1], raw[:, -1]
    samples = int(np.sum(~np.isnan(given)))
    sample_label = given[:samples].astype(int)
    test = np.loadtxt(TEST_FILE, delimiter=",")
    print(f"EM_trn.csv: N = {len(X)}, d = {X.shape[1]}, K = {K}, samples with a cluster number: "
        f"rows 1 to {samples} -> {sample_label.tolist()}")
    print(f"testing data: {len(test)} rows")

    C0, labels0, it0 = kmeans(X, np.zeros((K, X.shape[1])))
    _, _, _, H0, log0 = em(X, *start_from(X, C0, labels0))
    print("\nstart 1: k-means from 8 centers at the origin")
    print(f"  k-means: {it0} iterations, sizes {np.bincount(labels0, minlength=K).tolist()}, "
        f"samples 1 to 8 in k-means clusters {(labels0[:samples] + 1).tolist()}")
    print(f"  EM: {len(log0)} iterations, log-likelihood = {log0[-1][1]:.4f}, "
        f"samples 1 to 8 in EM clusters {(H0[:samples].argmax(axis=1) + 1).tolist()}")

    C, labels, it = kmeans(X, X[:samples].copy())
    print("\nstart 2: k-means from the 8 samples (center k starts at sample k)")
    print(f"  k-means: {it} iterations, sizes {np.bincount(labels, minlength=K).tolist()}, "
        f"J = {np.sum((X - C[labels]) ** 2):.4f}, samples 1 to 8 in k-means clusters {(labels[:samples] + 1).tolist()}")
    priors_init, means_init, covs_init = start_from(X, C, labels)
    priors, means, covs, H, log = em(X, priors_init, means_init, covs_init)
    r = H.argmax(axis=1)
    print("\nEM iterations (sizes = points whose largest posterior is in that cluster)")
    print(" it   log-likelihood      increase  sizes (EM clusters 1 to 8)                largest mean shift")
    for i, ll, inc, sizes, shift in log:
        print(f"{i:3d}  {ll:15.6f}  {inc:12.6f}  {str(sizes.tolist()):42s} {shift:10.6f}")
    print(f"converged after {len(log)} iterations, log-likelihood never went down: "
        f"{all(row[2] >= -1e-9 for row in log)}")
    print(f"  EM: samples 1 to 8 have their largest posterior in EM clusters {(r[:samples] + 1).tolist()}")
    plot_loglik(log, LOGLIK_FILE)
    print(f"saved {LOGLIK_FILE.name}")

    G = log_joint(X[:samples], priors, means, covs)
    print("\nlog P(G_i) p(x | G_i) of the 8 samples (rows = sample, columns = EM cluster)")
    for t in range(samples):
        print(f"  sample {t + 1}: " + " ".join(f"{v:9.2f}" for v in G[t]))
    rows, cols = linear_sum_assignment(-G)
    name = np.zeros(K, dtype=int)
    name[cols] = sample_label[rows]
    print(f"one-to-one match with the largest sum: EM cluster -> cluster number {dict(enumerate(name.tolist(), 1))}, "
        f"sum = {G[rows, cols].sum():.4f} (keeping EM cluster k = sample k: {np.trace(G):.4f})")

    order = np.argsort(name)
    priors_init, means_init, covs_init = priors_init[order], means_init[order], covs_init[order]
    priors, means, covs, H = priors[order], means[order], covs[order], H[:, order]
    started = order + 1
    r = H.argmax(axis=1) + 1
    print(f"cluster 1 to 8 started from the k-means center of sample {started.tolist()}")
    print(f"samples 1 to 8 now have their largest posterior in clusters {r[:samples].tolist()}")
    plot_clusters(X, r, samples, CLUSTER_FILE)
    print(f"saved {CLUSTER_FILE.name}")

    print("\n(b) initial conditions of EM from k-means: P(G_i) = N_i / N, m_i = k-means center, S_i = covariance of cluster i")
    for i in range(K):
        print(f"\ncluster {i + 1} (k-means center of sample {started[i]}): N_i = {round(priors_init[i] * len(X))}, "
            f"P(G_{i + 1}) = {priors_init[i]:.6f}")
        print(f"m_{i + 1} =\n{show(means_init[i])}")
        print(f"S_{i + 1} =\n{show(covs_init[i], '{:8.2f}')}")

    print("\n(c) convergent clusters")
    for i in range(K):
        s = np.sqrt(np.diag(covs[i]))
        R = covs[i] / np.outer(s, s)
        print(f"\ncluster {i + 1}: P(G_{i + 1}) = {priors[i]:.6f}, sum of h_i = {priors[i] * len(X):.2f}, "
            f"points with largest h_i = {int(np.sum(r == i + 1))}")
        print(f"  mean of m_i = {means[i].mean():.4f}, standard deviations {s.min():.4f} to {s.max():.4f}, "
            f"average correlation {(R.sum() - len(s)) / (len(s) * (len(s) - 1)):.4f}, "
            f"smallest eigenvalue of S_i = {np.linalg.eigvalsh(covs[i]).min():.4f}")
        print(f"m_{i + 1} =\n{show(means[i])}")
        print(f"S_{i + 1} =\n{show(covs[i], '{:8.2f}')}")

    others, failed = random_starts(X, CHECK_RUNS)
    print(f"\ncheck: {CHECK_RUNS} runs of k-means from 8 random data points followed by EM ({failed} stopped by a singular S_i)")
    print(f"  log-likelihood: largest = {others.max():.4f}, median = {np.median(others):.4f}, smallest = {others.min():.4f}")
    print(f"  runs above the samples start ({log[-1][1]:.4f}): {int(np.sum(others > log[-1][1] + 1e-3))}")

    H_test, _ = e_step(test, priors, means, covs)
    predicted = H_test.argmax(axis=1) + 1
    with open(RESULT_FILE, "w", newline="") as f:
        for row, c in zip(test, predicted):
            f.write(",".join(f"{v:.10g}" for v in row) + f",{c}\n")
    print(f"\n(e) wrote {len(predicted)} rows to {RESULT_FILE.name}")
    print(f"testing rows per cluster: { {c: int(np.sum(predicted == c)) for c in range(1, K + 1)} }")
    print(f"largest posterior of the testing rows: median = {np.median(H_test.max(axis=1)):.4f}, "
        f"rows below 0.9 = {int(np.sum(H_test.max(axis=1) < 0.9))}")

if __name__ == "__main__":
    main()
