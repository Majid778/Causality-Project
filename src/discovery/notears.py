"""NOTEARS linear causal discovery implementation.

Implements NOTEARS linear (Zheng et al. 2018, "DAGs with NO TEARS") from
scratch using scipy augmented Lagrangian. NOTEARS is not included in
causal-learn 0.1.4.4, so this is a direct implementation of the algorithm.

Reference: Zheng, X., Aragam, B., Ravikumar, P., & Xing, E. P. (2018).
    DAGs with NO TEARS: Continuous optimization for structure learning.
    NeurIPS 2018.
"""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from src.discovery.normalize import normalize_graph


def notears_linear(
    X: np.ndarray,
    lambda1: float = 0.1,
    max_iter: int = 100,
    h_tol: float = 1e-8,
    rho_max: float = 1e16,
) -> np.ndarray:
    """NOTEARS linear structure learning.

    Minimizes:
        0.5/n * ||X - X @ W||_F^2 + lambda1 * ||W||_1

    subject to the acyclicity constraint:
        h(W) = tr(e^(W * W)) - d = 0

    Uses the augmented Lagrangian method (ALM) with L-BFGS-B inner solver.
    W is split into W+ and W- (each >= 0) to handle L1 via box constraints:
        W = W+ - W-,  ||W||_1 = sum(W+) + sum(W-)

    Follows the ALM structure from the original NOTEARS paper:
        outer loop: update alpha (dual variable) and rho (penalty)
        inner loop: increase rho until acyclicity constraint decreases

    Args:
        X: (N, d) float64 data matrix. Mean-centered internally.
        lambda1: L1 sparsity penalty. Higher = sparser graph.
        max_iter: Maximum ALM outer iterations.
        h_tol: Convergence tolerance on the acyclicity constraint.
        rho_max: Maximum augmentation parameter (safeguard).

    Returns:
        (d, d) float64 weight matrix W. Apply threshold to get binary adj.
    """
    n, d = X.shape
    # Center data (standard preprocessing for NOTEARS)
    X = X - np.mean(X, axis=0, keepdims=True)

    def _h(W: np.ndarray) -> tuple[float, np.ndarray]:
        """h(W) = tr(e^(W*W)) - d and expm(W*W) for gradient computation."""
        E = expm(W * W)
        return float(np.trace(E)) - d, E

    def _func(w_split: np.ndarray) -> tuple[float, np.ndarray]:
        """Augmented Lagrangian with W = W+ - W-, W+,W- >= 0 (diag fixed at 0 via bounds)."""
        Wp = w_split[:d * d].reshape(d, d)
        Wm = w_split[d * d:].reshape(d, d)
        W = Wp - Wm

        # Least-squares loss
        M = X @ W
        R = X - M
        loss = 0.5 / n * float((R ** 2).sum())
        G_loss = -1.0 / n * X.T @ R  # (d, d)

        # Acyclicity constraint
        h_val, E = _h(W)
        G_h = E.T * W * 2  # gradient of h w.r.t. W

        # Augmented Lagrangian objective
        obj = loss + 0.5 * rho * h_val ** 2 + alpha * h_val + lambda1 * w_split.sum()

        # Gradient w.r.t. W (smooth part): ∂loss/∂W + (rho*h + alpha) * ∂h/∂W
        G_smooth = G_loss + (rho * h_val + alpha) * G_h  # (d, d)
        G_flat = G_smooth.flatten()

        # Chain rule: ∂obj/∂W+ = G_smooth + lambda1,  ∂obj/∂W- = -G_smooth + lambda1
        grad = np.concatenate([G_flat + lambda1, -G_flat + lambda1])
        return obj, grad

    # Bounds: diagonal entries fixed at 0 (no self-loops), off-diagonal >= 0
    # First d*d entries: W+, next d*d entries: W-
    bnds = [
        (0.0, 0.0) if (k % d == k // d) else (0.0, None)
        for _ in range(2)
        for k in range(d * d)
    ]

    # ALM outer loop (warm-started between outer iterations)
    w_est = np.zeros(2 * d * d)
    rho = 1.0
    alpha = 0.0
    h = np.inf

    for _ in range(max_iter):
        w_new, h_new = None, None

        # Inner loop: increase rho until acyclicity constraint decreases
        while rho < rho_max:
            sol = minimize(
                _func,
                w_est,  # warm start from previous solution
                method="L-BFGS-B",
                jac=True,
                bounds=bnds,
                options={"maxiter": 500, "ftol": 1e-8, "gtol": 1e-6},
            )
            w_new = sol.x
            W_cand = (w_new[:d * d] - w_new[d * d:]).reshape(d, d)
            h_new, _ = _h(W_cand)
            if h_new > 0.25 * h:
                rho = min(rho * 10, rho_max)
            else:
                break

        w_est = w_new  # warm start for next outer iteration
        h = h_new
        alpha += rho * h

        if h <= h_tol or rho >= rho_max:
            break

    W_est = (w_est[:d * d] - w_est[d * d:]).reshape(d, d)
    return W_est


class NOTEARSWrapper:
    """NOTEARS linear causal discovery wrapper.

    Implements NOTEARS (Zheng et al. 2018) from scratch using scipy ALM.
    Returns a binary adjacency matrix by thresholding the learned weights.

    Args:
        lambda1: L1 sparsity penalty. Higher = sparser graph.
            Typical values: 0.01 (dense), 0.1 (moderate), 0.5 (sparse).
        threshold: Weight magnitude threshold for binarizing the output.
            ROADMAP specifies reporting across {0.1, 0.3, 0.5}.
        max_iter: Maximum ALM outer iterations (default 100).
    """

    def __init__(
        self,
        lambda1: float = 0.1,
        threshold: float = 0.3,
        max_iter: int = 100,
    ) -> None:
        self.lambda1 = lambda1
        self.threshold = threshold
        self.max_iter = max_iter

    def run(self, X: np.ndarray) -> np.ndarray:
        """Run NOTEARS and return binary adjacency matrix.

        Args:
            X: (N, d) float array of observations. Cast to float64 internally.

        Returns:
            (d, d) binary int ndarray. adj[i, j] = 1 means i → j.
        """
        W = notears_linear(
            X.astype(np.float64),
            lambda1=self.lambda1,
            max_iter=self.max_iter,
        )
        return normalize_graph(W, threshold=self.threshold)
