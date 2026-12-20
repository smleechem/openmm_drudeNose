# Benchmark and validation notes

Measured using the previous experimental v2.5 binary (CPU fused + KE trim, kick fusion disabled). The streamlined PR source has not been rebuilt or retested. Native TgNH refers to a minimally compatibility-ported original, not an unmodified 2022 binary. Optimized NH is the separate OpenMM reduction patch motivated by openmm/openmm#5490; it is not included in this plugin patch.

![Benchmark](benchmark_ns_per_day.png)

| Particles | Native NH | Optimized NH | Native TgNH | Optimized TgNH | TgNH speedup |
|---:|---:|---:|---:|---:|---:|
| 6,165 | 188.210 | 213.471 | 145.044 | 230.474 | 1.589x |
| 12,285 | 145.737 | 157.851 | 121.472 | 163.981 | 1.350x |
| 24,570 | 90.542 | 94.563 | 83.126 | 94.427 | 1.136x |
| 49,140 | 50.761 | 51.698 | 48.838 | 50.815 | 1.040x |

Throughput in ns/day; particle counts include Drude particles. BMIM/BF4, mixed precision, 1 fs, target 300/1 K, coupling times 1 ps, chain length 3, 5 thermostat substeps, PME cutoff 1.2 nm, 10,000 warmup and 10,000 timed steps, one run per configuration. NH and TgNH have different thermostat decompositions; these comparisons are throughput comparisons, not trajectory-equivalence tests.

For 6,165 particles, double precision and deterministic forces, the tested v2.5 trim path and the v2.4 fused path agreed bitwise in positions, velocities, forces and kinetic energies at sampled steps through step 100. Potential energy was not bitwise identical, including repeated runs of the control binary; observed differences were on the order of 1e-10 kJ/mol. This is a limited regression test, not long-time physical validation. The benchmark used a weak Drude thermostat coupling; measured relative temperatures were above the 1 K target. Production thermal equilibration requires separate validation.

No force-field XML, PDB, cluster paths, compiled libraries or private logs are included. Benchmark input availability should be agreed with the data owners before public release.
