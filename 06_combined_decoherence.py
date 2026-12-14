
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, ket2dm, mesolve

# System parameters
Omega = 1.0
Delta = 0.0

# Initial quantum states
g = basis(2, 0)
e = basis(2, 1)
rho0 = ket2dm(g)

# Time values
tlist = np.linspace(0, 20, 1000)

# Excited-state projector
P_e = ket2dm(e)

# Hamiltonian
H = 0.5 * (Delta * sigmaz() + Omega * sigmax())

# Decoherence cases
cases = [
    ("Ideal system", 0.0, 0.0),
    ("Relaxation only", 0.3, 0.0),
    ("Pure dephasing only", 0.0, 0.3),
    ("Combined decoherence", 0.3, 0.3)
]

# Simulate each case
for label, gamma1, gamma_phi in cases:

    # Collapse operators
    c_ops = []

    if gamma1 > 0:
        C1 = np.sqrt(gamma1) * g * e.dag()
        c_ops.append(C1)

    if gamma_phi > 0:
        C_phi = np.sqrt(gamma_phi / 2) * sigmaz()
        c_ops.append(C_phi)

    # Solve the Lindblad master equation
    result = mesolve(
        H,
        rho0,
        tlist,
        c_ops=c_ops,
        e_ops=[P_e]
    )

    # Excited-state population
    population = result.expect[0]

from scipy.signal import find_peaks

# Find the first maximum
peaks, _ = find_peaks(population)

if len(peaks) > 0:
    first_peak = peaks[0]
    print(f"{label}")
    print(f"First maximum time: {tlist[first_peak]:.4f}")
    print(f"First maximum population: {population[first_peak]:.4f}")

# Population at the end of simulation
print(f"Population at t=20: {population[-1]:.4f}")
print("-------------------------")

# Plot each result
plt.plot(tlist, population, label=label)

# Graph settings
plt.xlabel("Time (arbitrary units)")
plt.ylabel("Excited-state population")
plt.title("Combined Effects of Relaxation and Pure Dephasing")
plt.legend()
plt.grid(True)
plt.ylim(0, 1.05)
plt.tight_layout()

# Save graph
plt.savefig("06_combined_decoherence.png", dpi=300)

# Display graph
plt.show()
