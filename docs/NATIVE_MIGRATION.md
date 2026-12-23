# Native runtime status

The composed runtime migration is complete for the published `v1.0.0-rc.2`
contract. This page remains as a stable link for older reports; installation and
architecture details now have dedicated guides.

- [Getting started](GETTING_STARTED.md): build and test the package.
- [Architecture](ARCHITECTURE.md): components and research boundaries.
- [Native runtime reference](architecture/NATIVE_RUNTIME.md): detailed behavior.
- [Behavioral contract](V1_CONTRACT.md): required invariants.
- [Versioning](VERSIONING.md): promotion and new specification freezes.

The immutable Python `spec-v0.9.5` remains the differential reference. Research
mechanisms are not automatically part of that native contract.

Historical native performance evidence is retained in the
[full-runtime benchmark](FULL_RUNTIME_BENCHMARK.md),
[scaling sweep](NATIVE_SCALING_SWEEP_V1.md),
[stage attribution](NATIVE_STAGE_ATTRIBUTION.md), and
[articulation attribution](ARTICULATION_ATTRIBUTION.md). Their timings describe
those workloads and revisions; they are not new measurements of the current tree.
