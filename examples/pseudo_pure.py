"""09 — Compare thermal, direct PPS and temporally averaged PPS initialization."""
import src as nmr

ss = nmr.SpinSystem(["H1", "C13"], 9.4, [8.02, 79.19], 9.9, 3.3,
                    evolution_mode="unitary")
ss.add_coupling(0, 1, 215)

for mode in ("thermal", "pps", "temporal_averaging"):
    sim = nmr.Simulator(ss, initialization="thermal" if mode == "temporal_averaging" else mode)
    if mode == "temporal_averaging":
        sim.prepare("00")

    print(mode, "effective diagonal:", sim.probabilities())
    # Thermal effective diagonals need not be valid quantum probabilities.
    print("Physical populations:", sim.probabilities(effective=False))
    sim.readout(500, 1024, 2, excite=True)
    nmr.visualization.dashboard(sim, filename=f"examples/results/init_{mode}.html")

# Direct PPS is an idealized initialization; prepare() simulates the actual
# temporal-averaging pulse sequences.
