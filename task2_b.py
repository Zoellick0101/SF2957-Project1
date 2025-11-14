import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.utils import shuffle
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, DotProduct
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder


# Load digits data
seed = 42
np.random.seed(seed)

digits = datasets.load_digits()
X = digits.data                     # (1797, 64)
y = digits.target.astype(int)       # (1797,)

X, y = shuffle(X, y, random_state=seed)
N, d = X.shape
enc = OneHotEncoder(sparse_output=False, categories='auto')
Y_onehot = enc.fit_transform(y.reshape(-1, 1))   # (1797, 10)


# GP-regression classifier function
def gp_regression_classifier(X_train, Y_train_onehot, X_test, y_test,
                            kernel, n_restarts_optimizer=2):
    K = Y_train_onehot.shape[1]               
    models = []
    for k in range(K):
        gp = GaussianProcessRegressor(
                 kernel=kernel,
                 alpha=1e-10,
                 n_restarts_optimizer=n_restarts_optimizer,
                 random_state=seed)
        gp.fit(X_train, Y_train_onehot[:, k])
        models.append(gp)

    def predict(X):
        preds = np.zeros((X.shape[0], K))
        for k, gp in enumerate(models):
            preds[:, k] = gp.predict(X)
        return np.argmax(preds, axis=1)

    y_train_pred = predict(X_train)
    y_test_pred  = predict(X_test)

    train_err = 1.0 - accuracy_score(y_train, y_train_pred)
    test_err  = 1.0 - accuracy_score(y_test,  y_test_pred)
    return train_err, test_err


# Experiment
N_train = N - int(N*0.3) 
train_sizes = [int(N_train*0.05), 
               int(N_train*0.1), 
               int(N_train*0.2), 
               int(N_train*0.4), 
               int(N_train*0.6), 
               int(N_train*0.8), 
               int(N_train)]

kernels = {
    "RBF (length_scale=1.0)": 1.0 * RBF(length_scale=1.0),
    "Linear (DotProduct)":    DotProduct(sigma_0=1.0)
}

results = {name: {"train": [], "test": []} for name in kernels}

X_test_fixed = X[-int(N*0.3):]
Y_test_onehot_fixed = Y_onehot[-int(N*0.3):]
y_test_fixed = y[-int(N*0.3):]

for size in train_sizes:
    X_train = X[:size]
    Y_train_onehot = Y_onehot[:size]
    y_train = y[:size]

    print(f"\n=== Training size = {size} ===")
    for name, kern in kernels.items():
        train_err, test_err = gp_regression_classifier(
                                 X_train, Y_train_onehot,
                                 X_test_fixed, y_test_fixed,
                                 kernel=kern, n_restarts_optimizer=2)

        results[name]["train"].append(train_err)
        results[name]["test"].append(test_err)

        print(f"{name:25} → train error: {train_err:.4f} | test error: {test_err:.4f}")


# plot results
plt.figure(figsize=(8, 5))
for name, res in results.items():
    plt.plot(train_sizes, res["test"],  marker='o', label=f"{name} (test)")
    # plt.plot(train_sizes, res["train"], marker='x', linestyle='--',
            #  label=f"{name} (train)")

plt.xlabel("Training set size")
plt.ylabel("Error rate")
plt.title("GP-Regression multi-class classifier -w Error rates on Digits")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("gp_classification_task2_b.png", dpi=300)
plt.show()