# problem 2

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "ex_q" / "DTregrs_trn.csv"
TEST_FILE = HERE / "ex_q" / "DTregrs_tst.csv"
RESULT_FILE = HERE / "submit" / "result2.csv"
PLOT_FILE = HERE / "submit" / "plt2_cart_pruning.png"
ALPHAS = np.concatenate([[0], np.logspace(1, 6, 21)])
FOLDS = 10
REPEATS = 5


def best_split(X, y):
    n, best = len(y), None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        x, r = X[order, j], y[order]
        s, q = np.cumsum(r), np.cumsum(r ** 2)
        n_left = np.arange(1, n)
        sse_left = q[:-1] - s[:-1] ** 2 / n_left
        sse_right = (q[-1] - q[:-1]) - (s[-1] - s[:-1]) ** 2 / (n - n_left)
        sse = np.where(x[1:] > x[:-1], sse_left + sse_right, np.inf)
        i = int(np.argmin(sse))
        if np.isfinite(sse[i]) and (best is None or sse[i] < best[0]):
            best = (sse[i], j, (x[i] + x[i + 1]) / 2)
    return best

def grow(X, y):
    tree = {key: [] for key in ("feature", "threshold", "left", "right", "value", "sse", "n", "depth")}

    def build(rows, depth):
        k = len(tree["n"])
        r = y[rows]
        for key, v in (("feature", -1), ("threshold", 0.0), ("left", -1), ("right", -1), ("value", r.mean()),
                ("sse", float(np.sum((r - r.mean()) ** 2))), ("n", len(rows)), ("depth", depth)):
            tree[key].append(v)
        if len(rows) < 2 or tree["sse"][k] <= 1e-9:
            return k
        split = best_split(X[rows], r)
        if split is None:
            return k
        _, j, t = split
        to_left = X[rows, j] <= t
        tree["feature"][k], tree["threshold"][k] = j, t
        tree["left"][k] = build(rows[to_left], depth + 1)
        tree["right"][k] = build(rows[~to_left], depth + 1)
        return k

    sys.setrecursionlimit(10000)
    build(np.arange(len(y)), 0)
    return {key: np.array(v) for key, v in tree.items()}

def prune(tree, alpha):
    keep = np.zeros(len(tree["n"]), dtype=bool)
    cost = tree["sse"] + alpha
    for k in range(len(keep) - 1, -1, -1):
        if tree["feature"][k] >= 0:
            as_split = cost[tree["left"][k]] + cost[tree["right"][k]]
            keep[k] = as_split < cost[k]
            cost[k] = min(as_split, cost[k])
    return keep

def predict(tree, keep, X):
    k = np.zeros(len(X), dtype=int)
    while keep[k].any():
        go = np.flatnonzero(keep[k])
        node = k[go]
        left = X[go, tree["feature"][node]] <= tree["threshold"][node]
        k[go] = np.where(left, tree["left"][node], tree["right"][node])
    return tree["value"][k]

def reachable(tree, keep):
    found, stack = [], [0]
    while stack:
        k = stack.pop()
        found.append(k)
        if keep[k]:
            stack += [tree["left"][k], tree["right"][k]]
    return np.array(found)

def cross_validate(X, y):
    errors = np.zeros(len(ALPHAS))
    for r in range(REPEATS):
        order = np.random.default_rng(r).permutation(len(y))
        for test in np.array_split(order, FOLDS):
            train = np.setdiff1d(order, test)
            tree = grow(X[train], y[train])
            for i, alpha in enumerate(ALPHAS):
                errors[i] += np.sum((predict(tree, prune(tree, alpha), X[test]) - y[test]) ** 2)
    return errors / (REPEATS * len(y))

def plot_pruning(sizes, train_mse, cv_mse, best, path):
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train_mse, "o-", markersize=3, label="training data")
    plt.plot(sizes, cv_mse, "o-", markersize=3, label=f"{REPEATS} x {FOLDS}-fold cross-validation")
    plt.plot(sizes[best], cv_mse[best], "r*", markersize=15, label=f"chosen tree ({sizes[best]} leaves)")
    plt.xscale("log")
    plt.xlabel("number of leaves")
    plt.ylabel("mean square error")
    plt.title("CART cost-complexity pruning (DTregrs_trn.csv)")
    plt.legend()
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    data = np.loadtxt(TRAIN_FILE, delimiter=",")
    X, y = data[:, :-1], data[:, -1]
    test = np.loadtxt(TEST_FILE, delimiter=",")
    print(f"DTregrs_trn.csv: N = {len(X)}, d = {X.shape[1]}, y from {y.min():.6g} to {y.max():.6g}, "
        f"mean of y = {y.mean():.6f}, variance of y = {y.var():.6f}")
    print(f"testing data: {len(test)} rows")

    tree = grow(X, y)
    full = tree["feature"] >= 0
    print(f"\nfully grown tree: {len(full)} nodes, {int(np.sum(~full))} leaves, depth {tree['depth'].max()}, "
        f"largest leaf N = {tree['n'][~full].max()}, training MSE = {np.mean((predict(tree, full, X) - y) ** 2):.6g}")

    a, b = tree["left"][0], tree["right"][0]
    print(f"\n(b) root: x{tree['feature'][0] + 1} <= {tree['threshold'][0]:.6g} goes left, otherwise right")
    print(f"root: N = {tree['n'][0]}, g = mean of y = {tree['value'][0]:.6f}, MSE = {tree['sse'][0] / tree['n'][0]:.6f}")
    print(f"left child: N = {tree['n'][a]}, g = {tree['value'][a]:.6f}, MSE = {tree['sse'][a] / tree['n'][a]:.6f}")
    print(f"right child: N = {tree['n'][b]}, g = {tree['value'][b]:.6f}, MSE = {tree['sse'][b] / tree['n'][b]:.6f}")
    print(f"MSE after the split = (SSE_left + SSE_right) / N = {(tree['sse'][a] + tree['sse'][b]) / tree['n'][0]:.6f}")
    print("best split of every feature at the root:")
    for j in range(X.shape[1]):
        sse, _, t = best_split(X[:, [j]], y)
        print(f"  x{j + 1} <= {t:.6g}: MSE after split = {sse / len(y):.6f}")

    cv_mse = cross_validate(X, y)
    keeps = [prune(tree, alpha) for alpha in ALPHAS]
    sizes = np.array([int(np.sum(~keep[reachable(tree, keep)])) for keep in keeps])
    train_mse = np.array([np.mean((predict(tree, keep, X) - y) ** 2) for keep in keeps])
    best = int(np.flatnonzero(cv_mse <= cv_mse.min() + 1e-9)[-1])
    print("\ncost-complexity pruning, alpha in squared error per leaf")
    print("       alpha  leaves  training MSE      CV MSE")
    for i, alpha in enumerate(ALPHAS):
        mark = "  <- chosen" if i == best else ""
        print(f"{alpha:12.2f}  {sizes[i]:6d}  {train_mse[i]:12.4f}  {cv_mse[i]:10.4f}{mark}")
    plot_pruning(sizes, train_mse, cv_mse, best, PLOT_FILE)
    print(f"saved {PLOT_FILE.name}")

    keep = keeps[best]
    used = reachable(tree, keep)
    fitted = predict(tree, keep, X)
    leaf_n = tree["n"][used[~keep[used]]]
    print(f"\n(a) pruned tree with alpha = {ALPHAS[best]:.2f}: {len(used)} nodes, {sizes[best]} leaves, "
        f"depth {tree['depth'][used].max()}, rows per leaf from {leaf_n.min()} to {leaf_n.max()} (median {np.median(leaf_n):g})")
    print(f"training MSE = {np.mean((fitted - y) ** 2):.4f}, R^2 = {1 - np.mean((fitted - y) ** 2) / y.var():.6f}")
    print(f"cross-validation MSE = {cv_mse[best]:.4f}, R^2 = {1 - cv_mse[best] / y.var():.6f}")
    print(f"different output values in the tree: {len(np.unique(tree['value'][used[~keep[used]]]))}")
    order = np.random.default_rng(0).permutation(len(y))
    valid, train = order[:len(y) // 5], order[len(y) // 5:]
    part = grow(X[train], y[train])
    error = np.abs(predict(part, prune(part, ALPHAS[best]), X[valid]) - y[valid])
    print(f"same alpha, tree grown on {len(train)} rows and tested on the other {len(valid)} rows "
        f"(the same split as problem 5): MSE = {np.mean(error ** 2):.4f}, median |error| = {np.median(error):.4f}")

    predicted = predict(tree, keep, test)
    with open(RESULT_FILE, "w", newline="") as f:
        for row, v in zip(test, predicted):
            f.write(",".join(f"{x:.10g}" for x in row) + f",{v:.10g}\n")
    print(f"\n(c) wrote {len(predicted)} rows to {RESULT_FILE.name}")
    print(f"testing outputs from {predicted.min():.6g} to {predicted.max():.6g}, mean {predicted.mean():.6g}")

if __name__ == "__main__":
    main()
