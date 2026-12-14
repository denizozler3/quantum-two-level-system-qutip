
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, sigmam, ket2dm, mesolve

# System parameters
Omega = 1.0
Delta = 0.0

# Relaxation rates
gamma_values = [0.0, 0.1, 0.3, 0.7]

# Initial state
g = basis(2, 0)
e = basis(2, 1)
rho0 = ket2dm(g)

# Time values
tlist = np.linspace(0, 20, 1000)

# Excited-state projector
P_e = ket2dm(e)

# Hamiltonian
H = 0.5 * (Delta * sigmaz() + Omega * sigmax())

# Simulate different relaxation rates
for gamma1 in gamma_values:

    # Relaxation operator: |g><e|
    C1 = np.sqrt(gamma1) * g * e.dag()

    # Solve the Lindblad master equation
    result = mesolve(H, rho0, tlist, c_ops=[C1], e_ops=[P_e])

    # Excited-state population
    population = result.expect[0]

    # Plot each result
    plt.plot(tlist, population, label=f"gamma1 = {gamma1}")

# Graph settings
plt.xlabel("Time (arbitrary units)")
plt.ylabel("Excited-state population")
plt.title("Effect of Relaxation on Rabi Oscillations")
plt.legend()
plt.grid(True)
plt.ylim(0, 1.05)
plt.tight_layout()

# Save the graph
plt.savefig("04_relaxation.png", dpi=300)

# Display the graph
plt.show()
