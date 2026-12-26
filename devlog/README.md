# Developer Log

Development history and optimization notes for ScaLERQEC.

## Entries

| Date | Topic | Summary |
|------|-------|---------|
| 2026-12-23 | [Verified sampling engine, any noise, rare events](2026-12-23_verified_engine.md) | A new engine with Lean proofs, five to forty times faster than Stim; one function that chooses its method; codes up to distance 25 and qLDPC codes |
| 2026-12-23 | [Audit of version 1.1.0](2026-12-23_audit.md) | 158 findings in the old code, with their outcomes |
| 2026-03-18 | [SIMD Optimization](2026-03-18_simd_optimization.md) | Memory layout and SIMD in the sampler of version 1.1: 20 to 57 times faster than one thread of Stim, with all cores |
