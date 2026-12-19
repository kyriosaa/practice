# problem 5

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "ex_q" / "DTregrs_trn.csv"
TEST_FILE = HERE / "ex_q" / "DTregrs_tst.csv"
RESULT_FILE = HERE / "submit" / "result5.csv"
TREE_RESULT_FILE = HERE / "submit" / "result2.csv"
CURVE_FILE = HERE / "submit" / "plt5_svr_validation.png"
COMPARE_FILE = HERE / "submit" / "plt5_svr_vs_tree.png"
GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1]
CS = [1, 10, 100, 1000, 10000]
EPSILON = 0.01
VALID = 0.2
TOL = 1e-3


def show(a):
    return np.array2string(np.asarray(a), formatter={"float_kind": lambda v: f"{v:.6g}"}, max_line_width=200)

def kernel(A, B, gamma):
    d2 = np.sum(A ** 2, axis=1)[:, None] + np.sum(B ** 2, axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0))

def smo(K, r, C, eps):
    N = len(r)
    y = np.r_[np.ones(N), -np.ones(N)]
    alpha = np.zeros(2 * N)
    v = np.r_[r - eps, r + eps]
    up, low = y > 0, y < 0
    it = 0
    while True:
        it += 1
        i = int(np.argmax(np.where(up, v, -np.inf)))
        gap = v[i] - np.min(np.where(low, v, np.inf))
        if gap <= TOL:
            break
        ki = K[i % N]
        b = v[i] - v
        a = np.maximum(2 - 2 * np.r_[ki, ki], 1e-12)
        j = int(np.argmin(np.where(low & (b > 0), -b * b / a, np.inf)))
        kj = K[j % N]
        step = min(b[j] / a[j], C - alpha[i] if y[i] > 0 else alpha[i], alpha[j] if y[j] > 0 else C - alpha[j])
        alpha[i] += y[i] * step
        alpha[j] -= y[j] * step
        for t in (i, j):
            up[t] = alpha[t] < C if y[t] > 0 else alpha[t] > 0
            low[t] = alpha[t] > 0 if y[t] > 0 else alpha[t] < C
        d = step * (ki - kj)
        v[:N] -= d
        v[N:] -= d
    coef = alpha[:N] - alpha[N:]
    free = (alpha > 0) & (alpha < C)
    if free.any():
        return coef, float(np.mean(v[free])), it
    top = ((alpha >= C) & (y < 0)) | ((alpha <= 0) & (y > 0))
    bottom = ((alpha >= C) & (y > 0)) | ((alpha <= 0) & (y < 0))
    return coef, (np.max(v[top]) + np.min(v[bottom])) / 2, it

def fit(X, r, gamma, C):
    mean, std, r_mean, r_std = X.mean(axis=0), X.std(axis=0), r.mean(), r.std()
    Z = (X - mean) / std
    coef, w0, it = smo(kernel(Z, Z, gamma), (r - r_mean) / r_std, C, EPSILON)
    sv = coef != 0
    return {"mean": mean, "std": std, "r_mean": r_mean, "r_std": r_std, "gamma": gamma, "C": C, "Z": Z[sv],
        "coef": coef[sv], "w0": w0, "iterations": it, "bounded": int(np.sum(np.abs(coef) >= C - 1e-9))}

def predict(model, X):
    Z = (X - model["mean"]) / model["std"]
    return model["r_mean"] + model["r_std"] * (kernel(Z, model["Z"], model["gamma"]) @ model["coef"] + model["w0"])

def plot_validation(mse, path):
    plt.figure(figsize=(8, 5))
    for a, gamma in enumerate(GAMMAS):
        plt.plot(CS, mse[a], "o-", label=f"gamma = {gamma:g}")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("C")
    plt.ylabel("validation MSE")
    plt.title(f"SVR with K(x, y) = exp(-gamma ||x - y||^2), epsilon = {EPSILON:g} (DTregrs_trn.csv)")
    plt.legend()
    plt.grid(True, which="both")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_compare(svr, tree, path):
    plt.figure(figsize=(6.5, 6))
    plt.scatter(svr, tree, s=6)
    low, high = min(svr.min(), tree.min()), max(svr.max(), tree.max())
    plt.plot([low, high], [low, high], "r--", label="same output")
    plt.xlabel("SVR output f(x) (result5.csv)")
    plt.ylabel("regression tree output (result2.csv)")
    plt.title("Outputs on the 800 testing rows")
    plt.legend()
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    data = np.loadtxt(TRAIN_FILE, delimiter=",")
    X, y = data[:, :-1], data[:, -1]
    test = np.loadtxt(TEST_FILE, delimiter=",")
    print(f"DTregrs_trn.csv: N = {len(X)}, d = {X.shape[1]}, mean of r = {y.mean():.6f}, std of r = {y.std():.6f}")
    print(f"testing data: {len(test)} rows")
    print(f"epsilon = {EPSILON} after scaling r, which is {EPSILON * y.std():.4f} in the units of r")

    order = np.random.default_rng(0).permutation(len(y))
    valid, train = order[:int(VALID * len(y))], order[int(VALID * len(y)):]
    print(f"\nvalidation: fit on {len(train)} rows, test on the other {len(valid)} rows")
    print("  gamma       C  SMO iterations  support vectors  |coef| = C  training MSE  validation MSE")
    mse = np.zeros((len(GAMMAS), len(CS)))
    best_mse = np.inf
    for a, gamma in enumerate(GAMMAS):
        for b, C in enumerate(CS):
            model = fit(X[train], y[train], gamma, C)
            train_mse = np.mean((predict(model, X[train]) - y[train]) ** 2)
            error = np.abs(predict(model, X[valid]) - y[valid])
            mse[a, b] = np.mean(error ** 2)
            if mse[a, b] < best_mse:
                best_mse, best_error = mse[a, b], error
            print(f"{gamma:7g}  {C:6g}  {model['iterations']:14d}  {len(model['coef']):15d}  {model['bounded']:10d}  "
                f"{train_mse:12.4f}  {mse[a, b]:14.4f}", flush=True)
    plot_validation(mse, CURVE_FILE)
    print(f"saved {CURVE_FILE.name}")
    a, b = np.unravel_index(np.argmin(mse), mse.shape)
    gamma, C = GAMMAS[a], CS[b]
    print(f"best: gamma = {gamma:g} (s = {1 / np.sqrt(2 * gamma):.4f}), C = {C:g}, validation MSE = {mse[a, b]:.4f}, "
        f"R^2 = {1 - mse[a, b] / y[valid].var():.6f}")
    worst = np.argsort(best_error)[::-1][:5]
    print(f"median |error| = {np.median(best_error):.4f}, the 5 largest errors are "
        f"{np.sum(best_error[worst] ** 2) / np.sum(best_error ** 2):.1%} of the squared error, "
        f"MSE without them = {np.mean(np.delete(best_error, worst) ** 2):.4f}")
    for t in worst:
        print(f"  training row {valid[t] + 1}: r = {y[valid[t]]:.2f}, |error| = {best_error[t]:.4f}")
    print(f"largest r of all {len(y)} rows = {y.max():.2f} (training row {np.argmax(y) + 1}), "
        f"smallest r = {y.min():.2f} (training row {np.argmin(y) + 1})")

    model = fit(X, y, gamma, C)
    fitted = predict(model, X)
    print(f"\n(a) final SVR on all {len(y)} rows with K(x, y) = exp(-{gamma:g} ||z - z'||^2), C = {C:g}, epsilon = {EPSILON}")
    print(f"SMO iterations = {model['iterations']}, support vectors = {len(model['coef'])} of {len(y)}, "
        f"with |coef| = C: {model['bounded']}, w0 = {model['w0']:.6f}")
    print(f"training MSE = {np.mean((fitted - y) ** 2):.4f}, R^2 = {1 - np.mean((fitted - y) ** 2) / y.var():.8f}, "
        f"rows outside the epsilon tube: {int(np.sum(np.abs(fitted - y) > EPSILON * y.std() + 1e-6))}")
    print(f"z = (x - mean) / std with\nmean = {show(model['mean'])}\nstd = {show(model['std'])}")
    print(f"f(x) = {model['r_mean']:.6f} + {model['r_std']:.6f} * (sum_t coef_t K(z_t, z) + w0)")

    predicted = predict(model, test)
    with open(RESULT_FILE, "w", newline="") as f:
        for row, value in zip(test, predicted):
            f.write(",".join(f"{v:.10g}" for v in row) + f",{value:.10g}\n")
    print(f"\n(c) wrote {len(predicted)} rows to {RESULT_FILE.name}")
    print(f"testing outputs from {predicted.min():.6g} to {predicted.max():.6g}, mean {predicted.mean():.6g}")

    tree = np.loadtxt(TREE_RESULT_FILE, delimiter=",")[:, -1]
    difference = predicted - tree
    print(f"\n(b) testing outputs of the SVR vs the regression tree of problem 2 ({TREE_RESULT_FILE.name}):")
    print(f"mean |difference| = {np.mean(np.abs(difference)):.4f}, root mean square difference = "
        f"{np.sqrt(np.mean(difference ** 2)):.4f}, largest |difference| = {np.abs(difference).max():.4f}, "
        f"correlation = {np.corrcoef(predicted, tree)[0, 1]:.6f}")
    print(f"different output values: SVR {len(np.unique(np.round(predicted, 6)))}, tree {len(np.unique(tree))}")
    plot_compare(predicted, tree, COMPARE_FILE)
    print(f"saved {COMPARE_FILE.name}")

if __name__ == "__main__":
    main()
