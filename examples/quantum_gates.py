"""10 — Run a small quantum circuit, then inspect its logical output and spectrum."""
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [0, 0], 10, 3,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 215)
sim = nmr.Simulator(ss, initialization="pps", bitstring="00")

# Ideal logical sequence: |00> -> |10> -> |11>.
sim.X(0)
sim.CX(0, 1)
print("Effective density matrix:\n", sim.rho_eff)
print("Computed probabilities [00, 01, 10, 11]:", sim.probabilities())

# Readout does not append a logical gate or change the circuit output.
sim.readout(500, 1024, 2, excite=True)
nmr.visualization.dashboard(sim, filename="examples/results/quantum_gates.html")

# Try replacing CX with CZ: the expected final basis state is then |10>.
