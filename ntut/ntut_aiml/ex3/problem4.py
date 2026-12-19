# problem 4

from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TRAIN_FILE = HERE / "ex_q" / "SVMclsn_trn.csv"
TEST_FILE = HERE / "ex_q" / "SVMclsn_tst.csv"
RESULT_FILE = HERE / "submit" / "result4.csv"
PLOT_FILE = HERE / "submit" / "plt4_svm_cv.png"
CLASS_PLOT_FILE = HERE / "submit" / "plt4_svm_classes.png"
ORDERS = [1, 2, 3, 4]
CS = [0.1, 1, 10, 100, 1000]
FOLDS = 10
TOL = 1e-3


def show(a):
    return np.array2string(np.asarray(a), formatter={"float_kind": lambda v: f"{v:.6g}"}, max_line_width=200)

def kernel(A, B, q):
    return (A @ B.T + 1) ** q

def smo(K, r, C):
    n = len(r)
    alpha, G = np.zeros(n), -np.ones(n)
    diag = np.diag(K)
    it, gap = 0, np.inf
    while True:
        it += 1
        v = -r * G
        up = ((r > 0) & (alpha < C)) | ((r < 0) & (alpha > 0))
        low = ((r > 0) & (alpha > 0)) | ((r < 0) & (alpha < C))
        i = int(np.argmax(np.where(up, v, -np.inf)))
        gap = v[i] - np.min(np.where(low, v, np.inf))
        if gap <= TOL:
            break
        b = v[i] - v
        a = np.maximum(diag[i] + diag - 2 * K[i], 1e-12)
        j = int(np.argmin(np.where(low & (b > 0), -b ** 2 / a, np.inf)))
        step = min(b[j] / a[j], C - alpha[i] if r[i] > 0 else alpha[i], alpha[j] if r[j] > 0 else C - alpha[j])
        alpha[i] += r[i] * step
        alpha[j] -= r[j] * step
        G += step * r * (K[i] - K[j])
    free = (alpha > 0) & (alpha < C)
    if free.any():
        return alpha, -np.mean(r[free] * G[free]), it
    top = ((alpha >= C) & (r < 0)) | ((alpha <= 0) & (r > 0))
    bottom = ((alpha >= C) & (r > 0)) | ((alpha <= 0) & (r < 0))
    return alpha, -(np.min(r[top] * G[top]) + np.max(r[bottom] * G[bottom])) / 2, it

def train(K, y, C):
    models = []
    for ci, cj in combinations(np.unique(y), 2):
        rows = np.flatnonzero((y == ci) | (y == cj))
        r = np.where(y[rows] == ci, 1.0, -1.0)
        alpha, w0, it = smo(K[np.ix_(rows, rows)], r, C)
        sv = alpha > 0
        models.append({"pair": (int(ci), int(cj)), "rows": rows[sv], "coef": alpha[sv] * r[sv], "w0": w0,
            "alpha": alpha[sv], "iterations": it, "n": len(rows)})
    return models

def pair_accuracy(K, y, m):
    rows = np.flatnonzero((y == m["pair"][0]) | (y == m["pair"][1]))
    g = K[np.ix_(rows, m["rows"])] @ m["coef"] + m["w0"]
    return np.mean((g > 0) == (y[rows] == m["pair"][0]))

def votes(K_test, models, classes):
    count = np.zeros((K_test.shape[0], len(classes)), dtype=int)
    for m in models:
        g = K_test[:, m["rows"]] @ m["coef"] + m["w0"]
        ci, cj = (np.searchsorted(classes, c) for c in m["pair"])
        count[:, ci] += g > 0
        count[:, cj] += g <= 0
    return count

def predict(K_test, models, classes):
    return classes[np.argmax(votes(K_test, models, classes), axis=1)]

def cross_validate(Z, y, classes):
    accuracy = np.zeros((len(ORDERS), len(CS)))
    folds = np.array_split(np.random.default_rng(0).permutation(len(y)), FOLDS)
    for a, q in enumerate(ORDERS):
        K = kernel(Z, Z, q)
        for test in folds:
            train_rows = np.setdiff1d(np.arange(len(y)), test)
            for b, C in enumerate(CS):
                models = train(K[np.ix_(train_rows, train_rows)], y[train_rows], C)
                accuracy[a, b] += np.sum(predict(K[np.ix_(test, train_rows)], models, classes) == y[test])
        print(f"  q = {q}: " + "  ".join(f"C = {C:g}: {accuracy[a, b] / len(y):.4f}" for b, C in enumerate(CS)), flush=True)
    return accuracy / len(y)

def diagonal_view(X):
    u = np.ones(X.shape[1]) / np.sqrt(X.shape[1])
    along = X @ u
    return along / np.sqrt(X.shape[1]), np.linalg.norm(X - np.outer(along, u), axis=1)

def plot_classes(a, d, y, classes, path):
    plt.figure(figsize=(9, 6))
    for c in classes:
        plt.scatter(a[y == c], d[y == c], s=4, label=f"class {c}")
    plt.xlabel("mean of the 9 features (position along (1, 1, ..., 1))")
    plt.ylabel("distance from the line (1, 1, ..., 1)")
    plt.title("Classes of SVMclsn_trn.csv")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=3)
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def confusion(actual, predicted, classes):
    return np.array([[np.sum((actual == a) & (predicted == p)) for p in classes] for a in classes])

def plot_cv(accuracy, path):
    plt.figure(figsize=(8, 5))
    for a, q in enumerate(ORDERS):
        plt.plot(CS, accuracy[a], "o-", label=f"q = {q}")
    plt.xscale("log")
    plt.xlabel("C")
    plt.ylabel(f"{FOLDS}-fold cross-validation accuracy")
    plt.title("SVM with K(x, y) = (x^T y + 1)^q (SVMclsn_trn.csv)")
    plt.legend()
    plt.grid(True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()

def main():
    data = np.loadtxt(TRAIN_FILE, delimiter=",")
    X, y = data[:, :-1], data[:, -1].astype(int)
    test = np.loadtxt(TEST_FILE, delimiter=",")
    classes = np.unique(y)
    print(f"SVMclsn_trn.csv: N = {len(X)}, d = {X.shape[1]}, K = {len(classes)} classes {classes.tolist()}")
    print(f"rows per class: { {int(c): int(np.sum(y == c)) for c in classes} }")
    print(f"testing data: {len(test)} rows")

    a, d = diagonal_view(X)
    print("\nshape of the classes (a = mean of the features, d = distance from the line (1, 1, ..., 1))")
    print("class  rows  smallest a  largest a  mean d  largest d  largest gap in a")
    gaps = []
    for c in classes:
        s = np.sort(a[y == c])
        k = int(np.argmax(np.diff(s)))
        gaps.append((s[k + 1] - s[k], c, s[k]))
        print(f"{c:5d}  {len(s):4d}  {s[0]:10.2f}  {s[-1]:9.2f}  {d[y == c].mean():6.2f}  {d[y == c].max():9.2f}  "
            f"{s[k + 1] - s[k]:.2f} (from {s[k]:.2f} to {s[k + 1]:.2f})")
    gap, c, cut = max(gaps)
    print(f"class {c} has 2 groups split by its gap of {gap:.2f}:")
    for part in (y == c) & (a <= cut), (y == c) & (a > cut):
        R = np.corrcoef(X[part].T)
        print(f"  {np.sum(part)} rows with a from {a[part].min():.2f} to {a[part].max():.2f}, mean d = {d[part].mean():.2f}, "
            f"largest d = {d[part].max():.2f}, average correlation of the features = "
            f"{(R.sum() - len(R)) / (len(R) * (len(R) - 1)):.4f}")
    plot_classes(a, d, y, classes, CLASS_PLOT_FILE)
    print(f"saved {CLASS_PLOT_FILE.name}")

    mean, std = X.mean(axis=0), X.std(axis=0)
    Z, Z_test = (X - mean) / std, (test - mean) / std
    print(f"\nscaling z = (x - mean) / std with\nmean = {show(mean)}\nstd = {show(std)}")

    print(f"\n{FOLDS}-fold cross-validation accuracy, one-vs-one with {len(classes) * (len(classes) - 1) // 2} SVMs")
    accuracy = cross_validate(Z, y, classes)
    plot_cv(accuracy, PLOT_FILE)
    print(f"saved {PLOT_FILE.name}")
    a, b = np.unravel_index(np.argmax(accuracy), accuracy.shape)
    q, C = ORDERS[a], CS[b]
    print(f"best: q = {q}, C = {C:g}, cross-validation accuracy = {accuracy[a, b]:.4%}")

    K = kernel(Z, Z, q)
    models = train(K, y, C)
    predicted_train = predict(K, models, classes)
    print(f"\n(a) final SVMs on all {len(y)} rows with K(x, y) = (x^T y + 1)^{q}, C = {C:g}")
    print(f"training accuracy = {np.mean(predicted_train == y):.4%}")
    print("confusion matrix on the training data (rows = actual class, columns = predicted class):")
    print(confusion(y, predicted_train, classes))
    used = np.unique(np.concatenate([m["rows"] for m in models]))
    print(f"support vectors: {len(used)} different training rows are used by at least one SVM")

    C1 = CS[int(np.argmax(accuracy[ORDERS.index(1)]))]
    K1 = kernel(Z, Z, 1)
    linear = train(K1, y, C1)
    predicted_linear = predict(K1, linear, classes)
    print(f"\nfor comparison, linear SVMs (q = 1) with their best C = {C1:g} on all {len(y)} rows: "
        f"training accuracy = {np.mean(predicted_linear == y):.4%}")
    for m in linear:
        right = pair_accuracy(K1, y, m)
        if right < 1:
            print(f"  g_{m['pair'][0]},{m['pair'][1]} can't separate its {m['n']} rows: {right:.4%} right, "
                f"{int(round((1 - right) * m['n']))} wrong")
    print(confusion(y, predicted_linear, classes))

    print(f"\n(c) the {len(models)} learned discriminants g_ij(x) = sum_t alpha_t r_t (z_t^T z + 1)^{q} + w0, "
        f"class i if g_ij(x) > 0, otherwise class j")
    print(" i  j   rows  SMO iterations  support vectors  alpha = C           w0  training accuracy")
    for m in models:
        print(f"{m['pair'][0]:2d} {m['pair'][1]:2d}  {m['n']:5d}  {m['iterations']:14d}  {len(m['rows']):15d}  "
            f"{int(np.sum(m['alpha'] >= C - 1e-9)):9d}  {m['w0']:11.6f}  {pair_accuracy(K, y, m):17.4%}")

    print("\nsupport vectors of every g_ij (training row: alpha_t r_t)")
    for m in models:
        terms = ", ".join(f"{t + 1}: {c:+.6e}" for t, c in zip(m["rows"], m["coef"]))
        print(f"g_{m['pair'][0]},{m['pair'][1]}: w0 = {m['w0']:.6f}; {terms}")

    K_test = kernel(Z_test, Z, q)
    votes_test = votes(K_test, models, classes)
    predicted = classes[np.argmax(votes_test, axis=1)]
    with open(RESULT_FILE, "w", newline="") as f:
        for row, c in zip(test, predicted):
            f.write(",".join(f"{v:.10g}" for v in row) + f",{c}\n")
    print(f"\n(b) wrote {len(predicted)} rows to {RESULT_FILE.name}")
    print(f"testing rows per class: { {int(c): int(np.sum(predicted == c)) for c in classes} }")
    top = np.sort(votes_test, axis=1)
    print(f"testing rows that won all {len(classes) - 1} of their votes: {int(np.sum(top[:, -1] == len(classes) - 1))}, "
        f"rows with a tie for the most votes: {int(np.sum(top[:, -1] == top[:, -2]))}")
    a_test, d_test = diagonal_view(test)
    for t in np.flatnonzero(top[:, -1] == top[:, -2]):
        tied = classes[votes_test[t] == top[t, -1]]
        print(f"  testing row {t + 1} (a = {a_test[t]:.2f}, d = {d_test[t]:.2f}): votes {votes_test[t].tolist()}, "
            f"tie between classes {tied.tolist()}, given class {predicted[t]} (the smaller class number)")
        for m in models:
            g = K_test[t, m["rows"]] @ m["coef"] + m["w0"]
            winner, loser = m["pair"] if g > 0 else m["pair"][::-1]
            if loser in tied:
                print(f"    class {loser} lost to class {winner}: g_{m['pair'][0]},{m['pair'][1]} = {g:+.6f}")

if __name__ == "__main__":
    main()
