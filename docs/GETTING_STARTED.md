# Getting started

Run commands from the repository root. Research demos and the native runtime
have different installation requirements.

## 1. Try pattern discovery without compiling Rust

Python 3.11 or later is sufficient for this self-contained demo:

```bash
python research/pattern_discovery_demo.py
```

It discovers one typed relation pattern from four episodes, validates it on four
separate episodes, and answers eight queries about unseen entity triples. The
output also includes no-rule, reversed-role, changed-world, and complexity-cost
controls. This is a small synthetic mechanism check, not an external benchmark.
See the [discovery contract](CORTEX_PATTERN_DISCOVERY_V0_1.md) for its assumptions.

## 2. Install the native runtime

Requirements: Python 3.11+, a Rust toolchain managed by rustup, and build tools
for your platform. [`rust-toolchain.toml`](../rust-toolchain.toml) pins Rust
1.98.1; [`pyproject.toml`](../pyproject.toml) defines the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install "maturin==1.15.0" pytest numpy scipy
python -m pip install -e .
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.
The editable install builds the Rust extension. The import name is `cortex`;
the distribution name is `cortex-reasoner`.

## 3. Process structured observations

After the native installation:

```python
from cortex import CortexRuntime, ObservationFrame, train_dataset

runtime = CortexRuntime(feature_dim=8, max_entities=32, budget=24)
frame = ObservationFrame(
    detections=((1.0, 0.0, 0.2, 0.0, 0.3, 0.0, 0.4, 0.0),),
    outcome=1.0,
    provenance="example:0",
)
report = train_dataset(runtime, [frame])
print(report.frames)
snapshot = report.snapshot_json
```

This checks the ingestion path; one observation does not establish a learned
rule. Supply frames in chronological order and use a consistent feature space.
For arbitrary neural embeddings, configure identity-only nuisance transforms
unless other transformations have a justified meaning. See
[Perception adapter](CORTEX_PERCEPTION_ADAPTER_V0_1.md) for that boundary.

For typed subject–relation–object evidence, start with the
[knowledge feed](GENERAL_KNOWLEDGE_FEED_V0_1.md). For a generated-video plumbing
demo, see the [perception instructions](CORTEX_PERCEPTION_ADAPTER_V0_1.md);
that optional path needs NumPy and ffmpeg.

## 4. Validate a change

Documentation and repository checks need only Python:

```bash
python scripts/check_markdown_integrity.py
python scripts/check_version_consistency.py
python scripts/audit_repo.py
git diff --check
```

After installing the native package, run the relevant tests, for example:

```bash
python -m pytest tests/test_autonomy.py tests/test_native_runtime.py -q
cargo fmt --all -- --check
cargo test -p cortex-core -p cortex-articulation -p cortex-graph -p cortex-memory -p cortex-runtime --release
```

[Ordinary CI](../.github/workflows/ci.yml) defines the maintained Rust, Python,
and packaging checks. The [research catalogue](research/README.md) links the
separate protocols and campaign commands. Run a full research campaign only
when its scope and data-separation rules are appropriate to the change.
