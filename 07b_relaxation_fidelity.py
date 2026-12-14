
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, sigmam, mesolve

# Initial and target states
g = basis(2, 1)
e = basis(2, 0)

# Simulation parameters
Omega = 1.0
Delta = 0.0
T_pi = np.pi / Omega
tlist = np.linspace(0, T_pi, 1000)

# Relaxation rates from Table 3.1
gamma1_values = [0, 0.1, 0.3, 0.7]

# Store fidelity results
fidelity_values = []

# Hamiltonian
H = 0.5 * Omega * sigmax() + 0.5 * Delta * sigmaz()

# Target-state projector
P_e = e.proj()

for gamma1 in gamma1_values:

    # Energy relaxation collapse operator
    c_ops = [np.sqrt(gamma1) * sigmam()]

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

    print(f"Relaxation rate = {gamma1:.1f}, Fidelity = {F:.4f}")

# Plot
plt.figure(figsize=(8, 5))

plt.plot(
    gamma1_values,
    fidelity_values,
    marker="o",
    color="darkred",
    linewidth=2,
    markersize=7
)

plt.xlabel("Relaxation Rate (gamma_1)")
plt.ylabel("Target State Fidelity")
plt.title("Effect of Energy Relaxation on Single-Qubit State Transfer")

plt.xticks(gamma1_values)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save figure
plt.savefig("07b_relaxation_fidelity.png", dpi=300)

plt.show()
