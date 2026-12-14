
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, ket2dm, mesolve

# System parameters
Delta = 0.0
Omega_values = [0.5, 1.0, 2.0]

# Initial state
g = basis(2, 0)
e = basis(2, 1)
rho0 = ket2dm(g)

# Time values
tlist = np.linspace(0, 20, 1000)

# Excited-state projector
P_e = ket2dm(e)

# Simulate different Rabi frequencies
for Omega in Omega_values:

    # Hamiltonian
    H = 0.5 * (Delta * sigmaz() + Omega * sigmax())

    # Solve time evolution
    result = mesolve(H, rho0, tlist, c_ops=[], e_ops=[P_e])

    # Excited-state population
    population = result.expect[0]

    # Plot each result
    plt.plot(tlist, population, label=f"Omega = {Omega}")

# Graph settings
plt.xlabel("Time (arbitrary units)")
plt.ylabel("Excited-state population")
plt.title("Effect of Rabi Frequency on Rabi Oscillations")
plt.legend()
plt.grid(True)
plt.ylim(0, 1.05)
plt.tight_layout()

# Save the graph
plt.savefig("02_rabi_frequency.png", dpi=300)

# Display the graph
plt.show()
