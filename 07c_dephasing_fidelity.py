
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, mesolve

# Initial and target states
g = basis(2, 1)
e = basis(2, 0)

# Simulation parameters
Omega = 1.0
Delta = 0.0
T_pi = np.pi / Omega
tlist = np.linspace(0, T_pi, 1000)

# Pure dephasing rates from Table 3.1
gamma_phi_values = [0, 0.1, 0.3, 0.7]

# Store fidelity results
fidelity_values = []

# Hamiltonian
H = 0.5 * Omega * sigmax() + 0.5 * Delta * sigmaz()

# Target-state projector
P_e = e.proj()

for gamma_phi in gamma_phi_values:

    # Pure dephasing collapse operator
    c_ops = [np.sqrt(gamma_phi / 2) * sigmaz()]

    # Open-system time evolution
    result = mesolve(
        H,
        g,
        tlist,
        c_ops=c_ops,
        e_ops=[P_e]
    )

    # Fidelity at the end of the pi-pulse
    F = np.real(result.expect[0][-1])
    fidelity_values.append(F)

    print(f"Dephasing rate = {gamma_phi:.1f}, Fidelity = {F:.4f}")

# Plot
plt.figure(figsize=(8, 5))

plt.plot(
    gamma_phi_values,
    fidelity_values,
    marker="o",
    color="darkgreen",
    linewidth=2,
    markersize=7
)

plt.xlabel("Pure Dephasing Rate (gamma_phi)")
plt.ylabel("Target State Fidelity")
plt.title("Effect of Pure Dephasing on Single-Qubit State Transfer")

plt.xticks(gamma_phi_values)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save figure
plt.savefig("07c_dephasing_fidelity.png", dpi=300)

plt.show()
