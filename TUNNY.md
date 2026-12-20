# Building the OptunaHub wheel for Tunny

Build from the root of `whl-for-tunny` with Python 3.10 or later.

```sh
uv run --script build_tunny_optunahub.py
```

The third development build for Tunny 1.6.0 packages the 20 samplers in `TARGET_SAMPLERS` and [Terminator](package/callbacks/terminator/README.md) in `dist/tunny_optunahub-1.6.0.dev3-py3-none-any.whl`. Import samplers from `tunny_optunahub.samplers` and the early stopping evaluators from `tunny_optunahub.callbacks.terminator`. It requires every selected package and its license. It excludes examples, tests and bytecode. The build tools and archive timestamps are pinned for repeat builds. The script normalizes source and license line endings and stores the files without compression. This prevents differences between zlib versions from changing the wheel hash. The downstream distribution ZIP provides compression.

## Source and scope

- The registry base is OptunaHub `45d047e`. It includes the AutoSampler cache fix after `e08a2d5`.
- `ga-samplers-optuna-v51` at `32cbcc1` supplies the four GA samplers. A complete initial population of size N allows the next trial to use generation 1. NSGA-II uses Optuna's parent selection. Use the same fixed seed when resuming MOEA/D with three or more objectives to reproduce its neighborhood.
- `codex/named-constraints-optuna-51` at `1fc7707` adds support for Optuna trial constraints to AutoSampler, c-TPE, the GP acquisition functions, CARBO and Robust GP. Keep algorithm changes on registry branches so they can be contributed upstream.
- The second build added [MORBO](package/samplers/morbo/README.md) for fixed numeric spaces with multiple objectives and optional named constraints. Use Optuna 5.1.0 for its private ranking and hypervolume APIs.
- The wheel branch selects and packages modules. It includes `gp_acqf_samplers`, which was present in the 1.5.0 wheel but missing from the previous build script.

## Integration checks

Install the wheel with the target dependency lock and run `python -m pip check`. The Windows CPython 3.14 environment needs a compatible HEBO distribution. The validation environment used Optuna 5.1.0, OptunaHub 0.5.0 and HEBO 0.3.6+tunny.1.

For named constraints, call `trial.set_constraint(name, value)` before completing the trial and omit the legacy callback. Pass Optuna mutation objects to the GA samplers. Optuna 5.1.0 provides `PolynomialMutation` and independent resampling with `mutation=None`. The previous package-local mutation constructors are no longer exported.

MOEA/D takes a callable such as `moead.tchebycheff` or `moead.weighted_sum` for `scalar_aggregation_func`. It does not accept a top-level `swapping_prob`. Set that probability on `UniformCrossover` when applicable. Update callers and verify seeded suggestions before replacing the downstream wheel and its SHA-256 lock.
