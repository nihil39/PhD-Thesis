"""Toy fit of a pair potential with a learnable Bessel radial basis.

A Morse pair potential is fitted by a small MLP whose input is the Bessel basis
phi_n(r) = sqrt(2/rc) sin(k_n r) / r, multiplied by the polynomial cutoff
envelope f_c(r) (p = 5). As in DimeNet, the frequencies k_n (initialized at
n*pi/rc) are learned together with the MLP weights.

Requires only numpy and matplotlib: gradients are computed by hand
(backpropagation) and the parameters are updated with Adam.
"""
import numpy as np
import matplotlib.pyplot as plt

# --- settings (energies in eV, distances in Angstrom) ---
R_CUT, N_BASIS, N_HIDDEN, P_ENV = 5.0, 6, 16, 5
D_E, A_M, R_0 = 1.0, 1.4, 1.6                      # Morse parameters
LR0, BETA1, BETA2, EPS, N_STEPS = 0.01, 0.9, 0.999, 1e-8, 4000


# --- target, radial features and activation ---
def morse(r):
    """Morse pair potential, the target of the fit."""
    return D_E * ((1 - np.exp(-A_M * (r - R_0))) ** 2 - 1)


def bessel(r, k):
    """Bessel basis phi_n(r) = sqrt(2/rc) sin(k_n r)/r, shape (len(r), len(k))."""
    return np.sqrt(2 / R_CUT) * np.sin(np.outer(r, k)) / r[:, None]


def envelope(r, p=P_ENV):
    """Polynomial cutoff f_c(r): it and its first two derivatives vanish at R_CUT."""
    x = np.clip(r / R_CUT, 0, 1)
    return (1 - (p + 1) * (p + 2) / 2 * x**p + p * (p + 2) * x**(p + 1)
            - p * (p + 1) / 2 * x**(p + 2))


def silu(a):
    return a / (1 + np.exp(-a))


def dsilu(a):
    s = 1 / (1 + np.exp(-a))
    return s * (1 + a * (1 - s))


# --- model: E(r) = W2 . SiLU(W1 . [f_c(r) phi_n(r)] + b1) + b2 ---
def forward(p, r):
    B = envelope(r)[:, None] * bessel(r, p["k"])   # input features f_c * phi_n
    A = B @ p["W1"] + p["b1"]
    Z = silu(A)
    return (Z @ p["W2"] + p["b2"]).ravel(), (B, A, Z)


def gradients(p, r, t):
    """Mean squared error and its gradients with respect to all parameters."""
    y, (B, A, Z) = forward(p, r)
    dy = (2 * (y - t) / len(r))[:, None]
    dZ = dy @ p["W2"].T
    dA = dZ * dsilu(A)
    dB = dA @ p["W1"].T
    dk = np.sum(dB * envelope(r)[:, None] * np.sqrt(2 / R_CUT)
                * np.cos(np.outer(r, p["k"])), axis=0)
    grads = {"k": dk, "W1": B.T @ dA, "b1": dA.sum(0), "W2": Z.T @ dy, "b2": dy.sum(0)}
    return np.mean((y - t) ** 2), grads


# --- data and initial parameters ---
rng = np.random.default_rng(0)
r = np.linspace(1.0, R_CUT, 200)
target = morse(r)

params = {
    "k": np.arange(1, N_BASIS + 1) * np.pi / R_CUT,
    "W1": rng.normal(0, 1 / np.sqrt(N_BASIS), (N_BASIS, N_HIDDEN)),
    "b1": np.zeros(N_HIDDEN),
    "W2": rng.normal(0, 1 / np.sqrt(N_HIDDEN), (N_HIDDEN, 1)),
    "b2": np.zeros(1),
}
init = {name: p.copy() for name, p in params.items()}

# --- training with Adam and a cosine learning-rate decay ---
m = {n: np.zeros_like(p) for n, p in params.items()}
v = {n: np.zeros_like(p) for n, p in params.items()}
losses = []
for step in range(1, N_STEPS + 1):
    lr = LR0 * 0.5 * (1 + np.cos(np.pi * step / N_STEPS))
    loss, g = gradients(params, r, target)
    losses.append(loss)
    for n in params:
        m[n] = BETA1 * m[n] + (1 - BETA1) * g[n]
        v[n] = BETA2 * v[n] + (1 - BETA2) * g[n] ** 2
        mhat, vhat = m[n] / (1 - BETA1 ** step), v[n] / (1 - BETA2 ** step)
        params[n] -= lr * mhat / (np.sqrt(vhat) + EPS)

print("initial k:", np.round(init["k"], 3))
print("learned k:", np.round(params["k"], 3))
print(f"loss (MSE, eV^2): {losses[0]:.3e} -> {losses[-1]:.3e}")

# --- figure ---
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42,
})
y_init, _ = forward(init, r)
y_fit, _ = forward(params, r)

fig, ax = plt.subplots(figsize=(3.2, 2.4))
ax.axhline(0, color="#d9d8d3", lw=0.6, zorder=0)
ax.plot(r, y_init, color="#9a9993", lw=1.4, label="MLP, initial")
ax.plot(r, y_fit, color="#eb6834", lw=2.4, label="MLP, trained")
ax.plot(r, target, color="#0b0b0b", ls="--", lw=1.0, label="Morse (target)")
ax.set_xlabel(r"$r$ ($\mathrm{\AA}$)")
ax.set_ylabel(r"$E(r)$ (eV)")
ax.set_ylim(-1.3, 1.6)
ax.legend(loc="upper right")
fig.savefig("bessel_mlp_toy_fit.pdf", bbox_inches="tight")
plt.show()
