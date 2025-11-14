import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, DotProduct
from collections import Counter
import warnings

def evaluate_gp_classifier(Xtrain, ytrain, Xtest, ytest, kernel, optimizer=None, print_kernel=False):

    gpc = GaussianProcessClassifier(kernel=kernel, optimizer=optimizer)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            gpc.fit(Xtrain, ytrain)
        except Exception as e:
            return 1.0, 1.0, f"FIT_FAILED: {e}"

    yp_train = gpc.predict(Xtrain)
    train_error = np.mean(yp_train != ytrain)

    yp_test = gpc.predict(Xtest)
    test_error = np.mean(yp_test != ytest)

    fitted_kernel = None
    try:
        fitted_kernel = gpc.kernel_
    except Exception:
        fitted_kernel = None

    if print_kernel:
        print("Fitted kernel:", fitted_kernel)

    return train_error, test_error, fitted_kernel


def main():
    seed = 42
    np.random.seed(seed)

    # Load digits dataset
    digits = datasets.load_digits()
    X = digits.data
    y = digits.target
    n_classes = len(np.unique(y))

    # Stratified split: fix test set (30%)
    X_train_full, Xtest, y_train_full, ytest = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )

    # Scale features (fit on training full, apply to all)
    scaler = StandardScaler().fit(X_train_full)
    X_train_full = scaler.transform(X_train_full)
    Xtest = scaler.transform(Xtest)

    max_train = X_train_full.shape[0]

    # Choose training subset sizes (ensure at least number of classes)
    sizes = [
        max(n_classes, int(max_train * 0.05)),
        max(n_classes, int(max_train * 0.1)),
        max(n_classes, int(max_train * 0.2)),
        max(n_classes, int(max_train * 0.4)),
        max(n_classes, int(max_train * 0.6)),
        max(n_classes, int(max_train * 0.8)),
        max(n_classes, int(max_train * 1.0)),
    ]
    # Remove duplicates and sort
    sizes = sorted(list(dict.fromkeys(sizes)))

    # Kernels to test
    kernels = {
        "RBF": 1.0 * RBF(length_scale=1.0),
        "DotProduct": DotProduct()
    }

    results = {
        "RBF_noopt": {"sizes": [], "train": [], "test": [], "kernels": []},
        "RBF_opt": {"sizes": [], "train": [], "test": [], "kernels": []},
        "DotProduct": {"sizes": [], "train": [], "test": [], "kernels": []},
    }

    print("Total training pool size:", max_train)
    print("Test set size:", Xtest.shape[0])
    print("Training subset sizes to evaluate:", sizes)
    print("Number of classes:", n_classes)
    print("-" * 70)

    for Ntrain in sizes:
        Xtrain = X_train_full[:Ntrain]
        ytrain = y_train_full[:Ntrain]

        # Check class distribution in the sub-training set
        c = Counter(ytrain)
        missing_classes = [cls for cls in range(n_classes) if c[cls] == 0]
        if missing_classes:
            print(f"WARNING: Ntrain={Ntrain} misses classes {missing_classes}. Skipping this size.")
            continue

        # --- DotProduct (linear) ---
        tr_err, te_err, kf = evaluate_gp_classifier(Xtrain, ytrain, Xtest, ytest,
                                                    kernel=kernels["DotProduct"],
                                                    optimizer=None,  # no opt for linear (no hyperparams)
                                                    print_kernel=False)
        results["DotProduct"]["sizes"].append(Ntrain)
        results["DotProduct"]["train"].append(tr_err)
        results["DotProduct"]["test"].append(te_err)
        results["DotProduct"]["kernels"].append(kf)
        print(f"Kernel DotProduct, Train size {Ntrain}: Test error = {te_err:.3f}")

        # --- RBF without optimization (baseline) ---
        tr_err, te_err, kf = evaluate_gp_classifier(Xtrain, ytrain, Xtest, ytest,
                                                    kernel=kernels["RBF"],
                                                    optimizer=None,
                                                    print_kernel=False)
        results["RBF_noopt"]["sizes"].append(Ntrain)
        results["RBF_noopt"]["train"].append(tr_err)
        results["RBF_noopt"]["test"].append(te_err)
        results["RBF_noopt"]["kernels"].append(kf)
        print(f"Kernel RBF (no opt), Train size {Ntrain}: Test error = {te_err:.3f}; kernel_after_fit={kf}")

        # --- RBF with hyperparameter optimization (may print fitted kernel) ---
        tr_err, te_err, kf = evaluate_gp_classifier(Xtrain, ytrain, Xtest, ytest,
                                                    kernel=kernels["RBF"],
                                                    optimizer="fmin_l_bfgs_b",
                                                    print_kernel=True)
        results["RBF_opt"]["sizes"].append(Ntrain)
        results["RBF_opt"]["train"].append(tr_err)
        results["RBF_opt"]["test"].append(te_err)
        results["RBF_opt"]["kernels"].append(kf)
        print(f"Kernel RBF (opt), Train size {Ntrain}: Test error = {te_err:.3f}; kernel_after_fit={kf}")

        print("-" * 60)

    # Plot results: test error curves

    # --------------------------
    # Figure 1: Linear vs RBF (no opt)
    # --------------------------
    plt.figure(figsize=(10, 6))
    if results["DotProduct"]["sizes"]:
        plt.plot(results["DotProduct"]["sizes"], results["DotProduct"]["test"],
                marker='o', label="DotProduct")
    if results["RBF_noopt"]["sizes"]:
        plt.plot(results["RBF_noopt"]["sizes"], results["RBF_noopt"]["test"],
                marker='o', label="RBF (no opt)")

    plt.xlabel("Training Set Size")
    plt.ylabel("Test Error Rate")
    plt.title("GP Classification: DotProduct vs RBF (no opt)")
    plt.legend()
    plt.grid(True)
    plt.savefig("gp_classification_linear_vs_rbf.png", dpi=300)
    plt.show()

    # --------------------------
    # Figure 2: All three kernels
    # --------------------------
    plt.figure(figsize=(10, 6))
    if results["DotProduct"]["sizes"]:
        plt.plot(results["DotProduct"]["sizes"], results["DotProduct"]["test"],
                marker='o', label="DotProduct")
    if results["RBF_noopt"]["sizes"]:
        plt.plot(results["RBF_noopt"]["sizes"], results["RBF_noopt"]["test"],
                marker='o', label="RBF (no opt)")
    if results["RBF_opt"]["sizes"]:
        plt.plot(results["RBF_opt"]["sizes"], results["RBF_opt"]["test"],
                marker='o', label="RBF (opt)")

    plt.xlabel("Training Set Size")
    plt.ylabel("Test Error Rate")
    plt.title("GP Classification Performance on Digits (all kernels)")
    plt.legend()
    plt.grid(True)
    plt.savefig("gp_classification_all_kernels.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
