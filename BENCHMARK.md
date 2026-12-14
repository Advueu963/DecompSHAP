# Benchmarks

The experiments of the paper, the commands that run them and the folders the figure
scripts read. See [`paper_plot_scripts/README.md`](paper_plot_scripts/README.md) for
the mapping from result folders to figures.

## How the drivers work

All drivers under `experiments/` follow the same pattern.

- **One invocation runs one task**, selected with `--task-id` (or the environment
  variable `SLURM_ARRAY_TASK_ID`). By default a task is one (game, method) pair. The
  tasks are independent, so they can be run in a loop or as an array job of any
  scheduler.
- `--mode info` prints the number of tasks and `--mode dry-run` the task table without
  loading any data. `--methods` and `--games` restrict the pools; task ids index the
  restricted pools.
- A task writes one **shard** `results/<benchmark>/shards/<game>_<method>.json` with
  the squared error, runtime and peak memory per explained instance and budget. A task
  that is started again resumes after the last finished instance; `--override`
  recomputes.
- The **exact interactions** are computed once per game and cached under
  `ground_truths*/`. `--mode gt-only` fills the cache ahead of the runs, which avoids
  that parallel tasks of one game compute it at the same time.
- `experiments/plot/aggregate_budget_mse.py --results-dir results/<benchmark>` turns
  the shards into `results/<benchmark>/summary.csv` (mean and standard deviation of the
  normalised MSE, runtime and memory per game, method and budget).

Settings shared by the accuracy benchmarks, all driver defaults: 30 explained instances
per game, the ten interactions of largest absolute value as targets, a budget grid of
20 log-spaced points from `n + 1` to `min(2^n, 35000)` model evaluations, seed 0, greedy
pivot selection.

Method ids are `<estimator>[@<strategy>]`, e.g. `SelectionSVARM-set@clustered`; an id
without a strategy uses the global strategy. A method that is infeasible on a game (for
example KernelSHAP-IQ when its regression has too many unknowns, or an enumerating
strategy whose forced-player set is too large) writes a shard marked as skipped.

Game sets: `local_xai` and `tabarena` are the tree-model games of the paper's dataset
table, `midsize` further tree-model games, `all` these three together. `graph`, `tabpfn`
and `image` are the non-tree model classes (`modalities` = all three); they are separate
from `all`. The image games ship with the vendored shapiq, the TabPFN games are
generated as described [below](#tabpfn-games), and the graph games need the GraphSHAP-IQ
code and data described in the [README](README.md#data).

## Overview

| Experiment | Driver | Result folder |
|---|---|---|
| SII, order 2, all sampling strategies | `benchmark_budget_mse.py` | `results/benchmark_budget_mse`, `results/benchmark_budget_mse_modalities` |
| SII, orders 3 and 4 | `benchmark_higher_order_mse.py` | `results/benchmark_higher_order_mse/order{3,4}` |
| Banzhaf interactions, orders 2 to 4 | `benchmark_banzhaf_mse.py` | `results/benchmark_banzhaf_mse[_modalities][_order{3,4}]` |
| Target rules (top-10, random, mixed) | `benchmark_target_rules.py` | `results/benchmark_target_rules/order{2,3,4}/{top,random,mixed}` |
| Number of targets (regime map), pivot rule | `benchmark_interaction_tradeoff.py` | `results/benchmark_interaction_tradeoff*`, `results/benchmark_pivot_heatmap_*` |
| Decomposition example on CLIP | `figure1_clip_selection.py` | `results/figure1_clip` |

## TabPFN games

```bash
uv pip install "tabpfn>=8.1" openpyxl
uv run python experiments/precompute_tabpfn_games.py --list-datasets
uv run python experiments/precompute_tabpfn_games.py --task-id <0..179>
```

One task fits TabPFN on the training rows of a dataset and evaluates all `2^n`
coalitions of one test instance, with absent features masked by `+inf`, which TabPFN
treats as missing values. There are six datasets (California housing, bike sharing,
forest fires, adult census, real estate and credit-g, with 8 to 20 features) and 30
instances each; task id = `30 * dataset + instance`. The games are written to
`precomputed/<Dataset>_LocalExplanation_Game/<n>/`, where the benchmark drivers read
them. `--rows` selects the cap on the number of rows used (12,500 by default, 1,300
with `--rows small`). Existing files are kept unless `--override` is given.

## SII at order 2

```bash
# tree-model games: 34 games x 33 methods
uv run python experiments/benchmark_budget_mse.py --game-set all --strategies all --task-id <0..1121>
uv run python experiments/plot/aggregate_budget_mse.py --results-dir results/benchmark_budget_mse

# TabPFN, image classifiers and graph neural networks: 14 games x 33 methods
uv run python experiments/benchmark_budget_mse.py --game-set modalities --strategies all --task-id <0..461>
uv run python experiments/plot/aggregate_budget_mse.py --results-dir results/benchmark_budget_mse_modalities
```

`--strategies all` runs every Decomp estimator under the four sampling strategies
(global, per-target, max-sharing, clustered), which the sampling-strategy ablation
needs. The accuracy figures draw each estimator at the strategy listed in
`BEST_STRATEGY` (`experiments/plot/plot_budget_mse.py`);
`experiments/plot/compute_best_strategy.py` derives that table from the summary
(`--latex` prints the appendix table, `--check` compares it with `BEST_STRATEGY`).

Two flags add methods at the end of the pool, so the other task ids do not move:

- `--include-shapleig` adds the two ShaplEIG estimators. They run on games with at most
  32 players and on their own budget grid of 10 points up to 500 evaluations.
- `--include-selected` adds SHAP-IQ and SVARM-IQ restricted to the targets, the
  baselines of the runtime and memory figure.

## SII at orders 3 and 4

```bash
for order in 3 4; do
    uv run python experiments/benchmark_higher_order_mse.py --order $order --game-set all \
        --include-selected --task-id <id>
    uv run python experiments/benchmark_higher_order_mse.py --order $order --game-set modalities \
        --task-id <id>
    uv run python experiments/plot/aggregate_budget_mse.py \
        --results-dir results/benchmark_higher_order_mse/order$order
done
```

Each Decomp estimator runs at its best sampling strategy. The three games with more
than 1,000 players are left out (`--include-large` adds them). Both game sets write to
the same folder, so one summary per order holds all games.

The joint baselines estimate all interactions up to the order and become expensive: at
order 4 a single instance can take hours. `--parallelism game_approx_explain` makes one
task per (game, method, instance), and `--n-x-explains` together with `--methods` runs
a slow baseline on fewer instances. The appendix grids draw a curve only if it averages
at least three instances.

## Banzhaf interactions

```bash
uv run python experiments/benchmark_banzhaf_mse.py --game-set all --task-id <id>
uv run python experiments/benchmark_banzhaf_mse.py --game-set modalities --task-id <id>
uv run python experiments/benchmark_banzhaf_mse.py --game-set all --order 3 --task-id <id>   # also --order 4, modalities
```

followed by `aggregate_budget_mse.py --results-dir <folder>` for each result folder
(`results/benchmark_banzhaf_mse`, `..._modalities`, `..._order3`, `..._modalities_order3`,
and so on). At order 2 the SVARM, Monte Carlo and RegressionMSR Decomp estimators run
under all four sampling strategies; at orders 3 and 4 under the clustered strategy.
KernelSHAP-IQ is not defined for the Banzhaf index and is not part of this benchmark.

## Target rules

```bash
for order in 2 3 4; do
    uv run python experiments/benchmark_target_rules.py --order $order --mode gt-only --task-id <0..5>
    for rule in top random mixed; do
        uv run python experiments/benchmark_target_rules.py --order $order --targets $rule --task-id <0..65>
    done
done
```

Six tree-model games, three explained instances, a ten-point budget grid up to 16,384
evaluations, every Decomp estimator at its best strategy and the five joint baselines.
The three rules of an order share one ground-truth cache that holds all interactions of
the order. The shards store the plain MSE over the rule's targets and
`targets/<game>_<instance>.json` the top-10 energy that
`paper_plot_scripts/plot_gap_by_order.py` normalises by. The figure takes order 2 with
top-10 targets from the main benchmark above, so `--order 2 --targets top` is not
needed for it.

## Number of targets and pivot rule

`benchmark_interaction_tradeoff.py` varies the number of target interactions m at three
budgets. All runs below use

```bash
ARGS="--k-values 2 3 5 8 12 18 27 40 60 80 100 --budget-values 1000 5000 10000"
```

with the driver defaults of 10 explained instances, 3 runs and seed 0. Task ids are
`12 * game + method` over six games (AdultCensus, BreastCancer,
tabarena_diabetes130us, Corrgroups60, NHANESI, CommunitiesAndCrime); methods 0 to 5
are the Decomp estimators, 6 to 11 the joint baselines.

```bash
# regime map: Decomp estimators and joint baselines, greedy pivots
for order in 2 3 4; do
    uv run python experiments/benchmark_interaction_tradeoff.py --order $order --mode gt --task-id <0..5>
    uv run python experiments/benchmark_interaction_tradeoff.py --order $order $ARGS --task-id <0..71>
done

# greedy versus random pivots: the Decomp tasks again with random pivots
uv run python experiments/benchmark_interaction_tradeoff.py --pivot-selection random $ARGS \
    --results-dir results/benchmark_interaction_tradeoff_random --task-id <12 * game + 0..5>

# pivot heat map: both pivot rules on a game list that starts at credit_g
for rule in greedy random; do
    uv run python experiments/benchmark_interaction_tradeoff.py --pivot-selection $rule $ARGS \
        --games credit_g BreastCancer tabarena_diabetes130us Corrgroups60 NHANESI CommunitiesAndCrime \
        --results-dir results/benchmark_pivot_heatmap_$rule --task-id <12 * game + 0..5>
done
```

At orders 3 and 4 the driver skips the joint baselines that are infeasible on a game.
These shards are read directly by the figure scripts; no aggregation step is needed.

## Runtime and memory

`paper_plot_scripts/plot_cost_raw_by_order.py` reads the runtime and peak memory that
the order-2 and higher-order benchmarks record, at each game's largest budget below
`2^n`. It needs the runs with `--include-selected`. Runtimes are comparable only between
methods measured on the same hardware, so the methods of the figure (the Decomp
estimators for KernelSHAP, LeverageSHAP, MonteCarlo and RegressionMSR, and
KernelSHAP-IQ, SHAP-IQ restricted to the targets and ProxySHAP) should be timed in one
run per order; `--methods` selects them and `--results-dir` together with the figure
script's `--summary-csv` / `--shards-root` keeps such a run apart from the accuracy
results.

The recorded runtime is the wall time of the whole estimation, model evaluations
included, and the peak memory is the peak of the Python allocations during it
(`tracemalloc`). The regime benchmark above records the runtime without the model
evaluations instead.

## Decomposition example

```bash
uv pip install transformers
uv run python experiments/figure1_clip_selection.py
uv run python paper_plot_scripts/plot_figure1_clip.py
```

The first script explains the CLIP similarity between a photograph
(`experiments/assets/dog_and_hydrant.png`) and a caption with Decomp-OddSHAP and stores
the interactions in `results/figure1_clip`.
