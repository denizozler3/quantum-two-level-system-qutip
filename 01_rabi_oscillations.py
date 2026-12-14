
import numpy as np
import matplotlib.pyplot as plt
from qutip import basis, sigmax, sigmaz, ket2dm, mesolve

# System parameters
Omega = 1.0
Delta = 0.0

# Hamiltonian (hbar = 1)
H = 0.5 * (Delta * sigmaz() + Omega * sigmax())

# Ground and excited states
g = basis(2, 0)
e = basis(2, 1)

# Initial density matrix
rho0 = ket2dm(g)

# Time values
tlist = np.linspace(0, 20, 1000)

# Excited-state projector
P_e = ket2dm(e)

# Solve the time evolution
result = mesolve(H, rho0, tlist, c_ops=[], e_ops=[P_e])

# Excited-state population
population = result.expect[0]

# Plot
plt.plot(tlist, population)
plt.xlabel("Time (arbitrary units)")
plt.ylabel("Excited-state population")
plt.title("Rabi Oscillations")
plt.grid(True)
plt.ylim(0, 1.05)
plt.show()
# Save the graph
plt.savefig("01_rabi_oscillations.png", dpi=300)

# Display the graph
plt.show()

