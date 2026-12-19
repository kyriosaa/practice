# problem 1

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "ex_q" / "DTclsn_trn.csv"
TEST_FILE = HERE / "ex_q" / "DTclsn_tst.csv"
RESULT_FILE = HERE / "submit" / "result1.csv"
TREE_FILE = HERE / "submit" / "tree1.txt"
PLOT_FILE = HERE / "submit" / "plt1_cart_pruning.png"
CATEGORIES = [6, 4, 7, 5, 8, 4, 6]
K = 5
ALPHAS = np.round(np.arange(0, 5.01, 0.1), 2)
FOLDS = 10
REPEATS = 5


def gini(counts):
    n = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(n, 1)
    return 1 - np.sum(p ** 2, axis=-1)

def partitions(L):
    masks = np.arange(1, 2 ** (L - 1))
    return (masks[:, None] >> np.arange(L)) & 1 == 1

def best_split(X, y):
    best = None
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        if len(values) < 2:
            continue
        counts = np.array([np.bincount(y[X[:, j] == v], minlength=K + 1)[1:] for v in values])
        left_of = partitions(len(values))
        left = left_of.astype(float) @ counts
        right = counts.sum(axis=0) - left
        n_left, n_right = left.sum(axis=1), right.sum(axis=1)
        g = (n_left * gini(left) + n_right * gini(right)) / len(y)
        i = int(np.argmin(g))
        if best is None or g[i] < best[0] - 1e-12:
            best = (g[i], j, values[left_of[i]], values, n_left[i] >= n_right[i])
    return best

def grow(X, y):
    nodes = []

    def build(rows, depth):
        counts = np.bincount(y[rows], minlength=K + 1)[1:]
        node = {"n": len(rows), "counts": counts, "gini": float(gini(counts)), "depth": depth,
            "cls": int(np.argmax(counts)) + 1, "feature": -1}
        nodes.append(node)
        if node["gini"] == 0:
            return len(nodes) - 1
        split = best_split(X[rows], y[rows])
        if split is None:
            return len(nodes) - 1
        g, j, left_values, seen, unseen_left = split
        goes_left = np.zeros(CATEGORIES[j] + 1, dtype=bool)
        goes_left[1:] = unseen_left
        goes_left[seen] = False
        goes_left[left_values] = True
        node.update(feature=j, goes_left=goes_left, split_gini=float(g))
        k = len(nodes) - 1
        to_left = goes_left[X[rows, j]]
        node["left"] = build(rows[to_left], depth + 1)
        node["right"] = build(rows[~to_left], depth + 1)
        return k

    build(np.arange(len(y)), 0)
    return nodes

def prune(nodes, alpha):
    keep = np.zeros(len(nodes), dtype=bool)
    cost = np.zeros(len(nodes))
    for k in range(len(nodes) - 1, -1, -1):
        node = nodes[k]
        as_leaf = node["n"] - node["counts"].max() + alpha
        if node["feature"] < 0:
            cost[k] = as_leaf
            continue
        as_split = cost[node["left"]] + cost[node["right"]]
        keep[k] = as_split < as_leaf
        cost[k] = as_split if keep[k] else as_leaf
    return keep

def predict(nodes, keep, X):
    out = np.empty(len(X), dtype=int)
    for t, x in enumerate(X):
        k = 0
        while keep[k]:
            node = nodes[k]
            k = node["left"] if node["goes_left"][x[node["feature"]]] else node["right"]
        out[t] = nodes[k]["cls"]
    return out

def reachable(nodes, keep):
    found, stack = [], [0]
    while stack:
        k = stack.pop()
        found.append(k)
        if keep[k]:
            stack += [nodes[k]["left"], nodes[k]["right"]]
    return found

def leaves(nodes, keep):
    return sum(not keep[k] for k in reachable(nodes, keep))

def cross_validate(X, y):
    errors = np.zeros(len(ALPHAS))
    for r in range(REPEATS):
        order = np.random.default_rng(r).permutation(len(y))
        for test in np.array_split(order, FOLDS):
            train = np.setdiff1d(order, test)
            nodes = grow(X[train], y[train])
            for i, alpha in enumerate(ALPHAS):
                errors[i] += np.sum(predict(nodes, prune(nodes, alpha), X[test]) != y[test])
    return errors / (REPEATS * len(y))

def branch(node, side, allowed):
    j = node["feature"]
    mask = allowed[j] & (node["goes_left"] == (side == "left"))
    child = [a.copy() for a in allowed]
    child[j] = mask
    return f"x{j + 1} in {{{','.join(map(str, np.flatnonzero(mask)))}}}", child

def tree_lines(nodes, keep, k=0, text="root", allowed=None, depth=0):
    if allowed is None:
        allowed = [np.arange(L + 1) > 0 for L in CATEGORIES]
    node = nodes[k]
    line = f"{'|  ' * depth}{text}: N = {node['n']} [{' '.join(map(str, node['counts']))}]"
    if not keep[k]:
        return [line + f" => class {node['cls']}"]
    lines = [line]
    for side in ("left", "right"):
        text, child = branch(node, side, allowed)
        lines += tree_lines(nodes, keep, node[side], text, child, depth + 1)
    return lines

def confusion(actual, predicted):
    return np.array([[np.sum((actual == a) & (predicted == p)) for p in range(1, K + 1)] for a in range(1, K + 1)])

def plot_pruning(sizes, train_error, cv_error, best, path):
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, train_error, "o-", markersize=3, label="training data")
    plt.plot(sizes, cv_error, "o-", markersize=3, label=f"{REPEATS} x {FOLDS}-fold cross-validation")
    plt.plot(sizes[best], cv_error[best], "r*", markersize=15, label=f"chosen tree ({sizes[best]} leaves)")
    plt.xscale("log")
    plt.xlabel("number of leaves")
    plt.ylabel("misclassification rate")
    plt.title("CART cost-complexity pruning (DTclsn_trn.csv)")
    plt.legend()
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    data = np.loadtxt(TRAIN_FILE, delimiter=",").astype(int)
    X, y = data[:, :-1], data[:, -1]
    test = np.loadtxt(TEST_FILE, delimiter=",").astype(int)
    print(f"DTclsn_trn.csv: N = {len(X)}, d = {X.shape[1]}, K = {K} classes")
    print(f"rows per class: { {c: int(np.sum(y == c)) for c in range(1, K + 1)} }")
    print(f"categories per feature: {CATEGORIES}, categories seen: {[len(np.unique(X[:, j])) for j in range(7)]}")
    print(f"testing data: {len(test)} rows")

    nodes = grow(X, y)
    full = np.array([node["feature"] >= 0 for node in nodes])
    print(f"\nfully grown tree: {len(nodes)} nodes, {leaves(nodes, full)} leaves, "
        f"depth {max(node['depth'] for node in nodes)}, every leaf pure: "
        f"{all(node['gini'] == 0 for node, split in zip(nodes, full) if not split)}")
    print(f"training accuracy of the fully grown tree = {np.mean(predict(nodes, full, X) == y):.4%}")

    root = nodes[0]
    left, right = nodes[root["left"]], nodes[root["right"]]
    everything = [np.arange(L + 1) > 0 for L in CATEGORIES]
    print(f"\n(b) root: {branch(root, 'left', everything)[0]} goes left, {branch(root, 'right', everything)[0]} goes right")
    print(f"Gini index of the root = {root['gini']:.6f}  (class counts {root['counts'].tolist()})")
    print(f"left child: N = {left['n']} {left['counts'].tolist()}, Gini = {left['gini']:.6f}")
    print(f"right child: N = {right['n']} {right['counts'].tolist()}, Gini = {right['gini']:.6f}")
    print(f"Gini after the split = ({left['n']} * {left['gini']:.6f} + {right['n']} * {right['gini']:.6f}) / {root['n']}"
        f" = {root['split_gini']:.6f}, decrease = {root['gini'] - root['split_gini']:.6f}")
    print("best split of every feature at the root:")
    for j in range(7):
        g, _, left_values, _, _ = best_split(X[:, [j]], y)
        print(f"  x{j + 1}: {{{','.join(map(str, left_values))}}} vs the rest, Gini after split = {g:.6f}")

    cv_error = cross_validate(X, y)
    keeps = [prune(nodes, alpha) for alpha in ALPHAS]
    sizes = np.array([leaves(nodes, keep) for keep in keeps])
    train_error = np.array([np.mean(predict(nodes, keep, X) != y) for keep in keeps])
    best = int(np.flatnonzero(cv_error <= cv_error.min() + 1e-12)[-1])
    print(f"\ncost-complexity pruning, alpha in misclassified training rows per leaf")
    print("alpha  leaves  training error  CV error")
    for i, alpha in enumerate(ALPHAS):
        mark = "  <- chosen" if i == best else ""
        print(f"{alpha:5.1f}  {sizes[i]:6d}  {train_error[i]:14.4f}  {cv_error[i]:8.4f}{mark}")
    plot_pruning(sizes, train_error, cv_error, best, PLOT_FILE)
    print(f"saved {PLOT_FILE.name}")

    keep = keeps[best]
    used = reachable(nodes, keep)
    predicted_train = predict(nodes, keep, X)
    print(f"\n(a) pruned tree with alpha = {ALPHAS[best]}: {len(used)} nodes, {sizes[best]} leaves, "
        f"depth {max(nodes[k]['depth'] for k in used)}")
    print(f"training accuracy = {np.mean(predicted_train == y):.4%}, cross-validation accuracy = {1 - cv_error[best]:.4%}")
    print("confusion matrix on the training data (rows = actual class, columns = predicted class):")
    print(confusion(y, predicted_train))
    lines = tree_lines(nodes, keep)
    TREE_FILE.write_text("\n".join(lines) + "\n")
    print(f"wrote the entire tree ({len(lines)} lines) to {TREE_FILE.name}")

    predicted = predict(nodes, keep, test)
    with open(RESULT_FILE, "w", newline="") as f:
        for row, c in zip(test, predicted):
            f.write(",".join(map(str, row)) + f",{c}\n")
    print(f"\n(c) wrote {len(predicted)} rows to {RESULT_FILE.name}")
    print(f"testing rows per class: { {c: int(np.sum(predicted == c)) for c in range(1, K + 1)} }")

    total = X.sum(axis=1)
    rule = {}
    print("\nclasses of the training rows for every sum of the 7 category numbers")
    for s in np.unique(total):
        found = np.unique(y[total == s])
        rule[int(s)] = int(found[0]) if len(found) == 1 else 0
        print(f"  sum = {s:2d}: {int(np.sum(total == s)):4d} rows, classes {found.tolist()}")
    expected = np.array([rule.get(int(s), 0) for s in test.sum(axis=1)])
    print(f"testing rows with a sum seen in the training data: {int(np.sum(expected > 0))}, "
        f"the tree gives the same class as the sum for {int(np.sum(predicted == expected))} of them")

if __name__ == "__main__":
    main()
