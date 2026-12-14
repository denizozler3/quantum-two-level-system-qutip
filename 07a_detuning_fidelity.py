
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, mesolve

# Initial and target states
g = basis(2, 1)
e = basis(2, 0)

# Simulation parameters
Omega = 1.0
T_pi = np.pi / Omega
tlist = np.linspace(0, T_pi, 1000)

# Detuning values from Table 3.1
detuning_values = [0, 0.5, 1, 2]

# Store fidelity results
fidelity_values = []

# Target-state projector
P_e = e.proj()

for Delta in detuning_values:

    # Hamiltonian in the rotating frame
    H = 0.5 * Omega * sigmax() + 0.5 * Delta * sigmaz()

    # Closed-system time evolution
    result = mesolve(
        H,
        g,
        tlist,
        c_ops=[],
        e_ops=[P_e]
    )

    # Fidelity at the end of the pi-pulse
    F = np.real(result.expect[0][-1])
    fidelity_values.append(F)

    print(f"Detuning = {Delta:.1f}, Fidelity = {F:.4f}")

# Plot the results
plt.figure(figsize=(8, 5))

plt.plot(
    detuning_values,
    fidelity_values,
    marker="o",
    color="navy",
    linewidth=2,
    markersize=7
)

plt.xlabel("Detuning (Delta)")
plt.ylabel("Target-State Fidelity")
plt.title("Effect of Detuning on Single-Qubit State Transfer")

plt.xticks(detuning_values)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the figure
plt.savefig("07a_detuning_fidelity.png", dpi=300)

plt.show()


#