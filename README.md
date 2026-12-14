# DecompSHAP

Code for the paper **Selective Shapley Interaction Quantification via Decomposition**.

Shapley interactions tell how features act together, but the usual estimators compute
*all* interactions of an order at once. Often only a few of them matter: the pairs a
domain expert asks about, or the strongest ones found by a cheap screening. DecompSHAP
estimates exactly the interactions you select, and it does so with any Shapley-value
approximator you already trust (KernelSHAP, LeverageSHAP, SVARM, ...).

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Estimators](#estimators) and [sampling strategies](#sampling-strategies)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository layout](#repository-layout)

## How it works

A Shapley interaction is a difference of Shapley values of two smaller games. For a
pair of players $i$ and $j$ of a game $v$,

$$\phi_{ij}(v) = \phi_i\left(v^{+j}\right) - \phi_i\left(v^{-j}\right),
\qquad v^{+j}(S) = v(S \cup \lbrace j \rbrace), \quad v^{-j}(S) = v(S \setminus \lbrace j \rbrace),$$

where $v^{+j}$ is the game with player $j$ always present and $v^{-j}$ the game with $j$
always absent. An interaction of order $k$ forces $k-1$ players and combines $2^{k-1}$
such sub-games. Each sub-game is an ordinary Shapley-value problem, so any
Shapley-value approximator can solve it.

The estimators of this repository add two things that make this efficient:

- **Shared model evaluations.** The sub-games reuse the same evaluated coalitions
  instead of sampling each one separately (see [sampling strategies](#sampling-strategies)).
- **Few forced players.** When several targets are given, a greedy set cover chooses the
  forced player of each target so that as many targets as possible share sub-games.

Memory grows linearly with the number of players for a fixed number of targets, where
regression estimators of all pairs need quadratic space.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
git clone https://github.com/Advueu963/DecompSHAP.git
cd DecompSHAP
uv sync
```

This installs the package `selection_shap` together with the copy of
[shapiq](https://github.com/mmschlk/shapiq) in `shapiq_local/` (see
[Vendored shapiq](#vendored-shapiq)). shapiq's tree explainer is a C extension that is
compiled during installation, so a C compiler is required.

## Quick start

A game is any function that maps a batch of coalitions (one boolean row per coalition)
to their values.

To explain a prediction of a model, let absent features take a baseline value:

```python
import numpy as np
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from selection_shap import SelectionSVARM

X, y = make_regression(n_samples=500, n_features=10, random_state=0)
model = RandomForestRegressor(n_estimators=50, random_state=0).fit(X, y)
x_explain, baseline = X[0], X.mean(axis=0)


def game(coalitions: np.ndarray) -> np.ndarray:
    return model.predict(np.where(coalitions, x_explain, baseline))


estimator = SelectionSVARM(
    n=10, target_interaction=[(0, 1), (2, 3)], sampling_strategy="clustered", random_state=0
)
values = estimator.approximate(budget=500, game=game)
```

## Estimators

Every estimator takes the number of players `n`, the targets `target_interaction` (one
tuple or a list of tuples) and a `random_state`.

| Name in the paper | Class | Shapley-value approximator | Strategy in the paper |
|---|---|---|---|
| Decomp-KernelSHAP | `SelectionKernelSHAP` | KernelSHAP | per-target |
| Decomp-LeverageSHAP | `SelectionLeverageSHAP` | LeverageSHAP | per-target |
| Decomp-SVARM | `SelectionSVARM` | SVARM | clustered |
| Decomp-MonteCarlo | `SelectionMonteCarlo` | SHAP-IQ at order 1 | per-target |
| Decomp-RegressionMSR | `SelectionProxySHAP` | ProxySHAP (tree surrogate with a Monte Carlo correction) | global |
| Decomp-PolySHAP | `SelectionPolySHAP` | PolySHAP | clustered |
| Decomp-OddSHAP | `SelectionOddSHAP` | OddSHAP | per-target (fixed) |
| Decomp-ShaplEIG | `SelectionCentralShaplEIG`, `SelectionShaplEIG` | ShaplEIG | own adaptive sampling |

All of them estimate the Shapley interaction index. `SelectionSVARM`,
`SelectionMonteCarlo` and `SelectionProxySHAP` also estimate the Banzhaf interaction
index with `index="BII"`.

`SelectionSHAPIQ` is the generic estimator behind the named ones and accepts any shapiq
approximator class as `base_approximator_cls`. `SelectedSHAPIQ` and `SelectedSVARMIQ`
are SHAP-IQ and SVARM-IQ restricted to the targets; the paper uses them as runtime
baselines.

## Sampling strategies

The argument `sampling_strategy` decides how the sub-games share model evaluations.

| Strategy | What it does |
|---|---|
| `"global"` (default) | One coalition sample over all players, split among the sub-games. Shares the most evaluations. |
| `"per_target"` | A separate paired sample for the sub-games of each target. The budget is divided between the targets. |
| `"max_sharing"` | One paired sample over the players that are never forced; the forced players are enumerated exactly. Feasible while the targets force few players. |
| `"clustered"` | Groups targets that share no player into clusters and applies `"max_sharing"` inside each cluster. |

The last column of the estimator table lists the strategy with the lowest error for each
estimator, which is the one drawn in the paper's figures. The appendix of the paper
compares all four.

### Writing your own strategy

An estimator holds the targets and the base approximator, and its `approximate` method
hands the budget and the game to a strategy object. Each of the four strategies above is
one class in `selection_shap.strategies`. To add another, subclass `SamplingStrategy`,
implement `estimate(budget, game)` and pass the class (or an instance) as
`sampling_strategy`. The strategy reaches its estimator through `self.estimator`:
`target_list()` gives the targets and `make_base_approximator(n_players, seed_offset)`
builds the Shapley-value approximator for a sub-game.

The following strategy gives the two sub-games of every target pair their own share of the
budget and lets the base approximator sample them.

```python
import numpy as np
from selection_shap import SamplingStrategy, SelectionKernelSHAP
from selection_shap.strategies import Estimate


class IndependentPairs(SamplingStrategy):
    name = "independent_pairs"

    def estimate(self, budget, game):
        targets = self.estimator.target_list()
        share = budget // (2 * len(targets))
        baseline = float(game(np.zeros((1, self.n), dtype=bool))[0])
        values = {}
        for i, j in targets:
            others = [player for player in range(self.n) if player != j]
            phi = {}
            for forced in (True, False):   # player j forced in, then forced out

                def subgame(coalitions, forced=forced):
                    return game(np.insert(coalitions, j, forced, axis=1))

                solver = self.estimator.make_base_approximator(self.n - 1, seed_offset=forced)
                phi[forced] = solver.approximate(share, subgame)[(others.index(i),)]
            values[(i, j)] = float(phi[True] - phi[False])
        return Estimate(baseline, values, evaluations=1 + 2 * share * len(targets))


estimator = SelectionKernelSHAP(
    n=10, target_interaction=[(0, 1), (2, 5)], sampling_strategy=IndependentPairs
)
```

To change only one step of an existing strategy, subclass it. `GlobalStrategy` draws its
shared sample in `sample_and_shift`, and `PivotStrategy` leaves the solving of the
sub-games to `pairwise_phi` and `general_phi`; `GPGlobalStrategy` and the three pivot-based
strategies are built this way.

## Reproducing the paper

[`BENCHMARK.md`](BENCHMARK.md) lists the runs behind every figure and table, and
[`paper_plot_scripts/README.md`](paper_plot_scripts/README.md) the script of every
figure. In short, each benchmark is a set of independent tasks, followed by an
aggregation step and the figure scripts:

```bash
# how many tasks there are
uv run python experiments/benchmark_budget_mse.py --mode info --game-set all --strategies all
# one task = one (game, method) pair
uv run python experiments/benchmark_budget_mse.py --game-set all --strategies all --task-id 0
# after all tasks: one summary table, then the figures
uv run python experiments/plot/aggregate_budget_mse.py --results-dir results/benchmark_budget_mse
uv run python paper_plot_scripts/run_all.py
```

Results are written to `results/`, exact interactions are cached in `ground_truths*/`
and figures go to `figures/`. These folders are not part of the repository.

### Data

The tabular datasets are downloaded on first use (shapiq's benchmark datasets and
OpenML). The three other model classes work on games that are computed ahead of the
benchmark:

| Games | Where they come from |
|---|---|
| Image classifiers (`--game-set image`) | Shipped with the vendored shapiq (`shapiq_local/data/precomputed_games`); nothing to do. |
| TabPFN (`--game-set tabpfn`) | Generated by `experiments/precompute_tabpfn_games.py`, which evaluates TabPFN on every coalition of an instance and writes the games to `precomputed/`. See [`BENCHMARK.md`](BENCHMARK.md#tabpfn-games). |
| Graph neural networks (`--game-set graph`) | The models, datasets and the exact computation of GraphSHAP-IQ, [*Exact Computation of Any-Order Shapley Interactions for Graph Neural Networks*](https://arxiv.org/abs/2501.16944) (Muschalik et al., ICLR 2025). Place its code with the model checkpoints and TU datasets under `graphshapiq/`, so that `graphshapiq/shapiq/explainer/graph/` contains `graph_models/`, `ckpt/` and `graph_datasets/`. |


## Repository layout

```
src/selection_shap/      the estimators
  selection.py           SelectionSHAPIQ: targets, base approximator, assembly of the result
  estimators.py          the named estimators (KernelSHAP, SVARM, ...), one base approximator each
  strategies/            one class per sampling strategy
    base.py              SamplingStrategy, the interface an estimator calls
    pivot.py             PivotStrategy, shared by the strategies that force one pivot per target
    global_.py           "global"
    per_target.py        "per_target"
    max_sharing.py       "max_sharing"
    clustered.py         "clustered"
    callable.py          for base approximators that choose their own coalitions (ShaplEIG)
    gp_global.py         "global" with a sample chosen by one Gaussian process
  pivots.py              which players of a target are forced: pivot and cluster assignment
  subgames.py            index arithmetic and evaluation of reduced games
  sampling_weights.py    log-space sampling weights of the sub-games
  baselines.py           SHAP-IQ and SVARM-IQ restricted to the targets
  polyshap.py            PolySHAP as a Shapley-value approximator
  _central_shapleig.py   ShaplEIG with one Gaussian process shared by all sub-games
experiments/             benchmark drivers, one task per invocation
  plot/                  aggregation of results and shared plotting modules
paper_plot_scripts/      one script per figure of the paper
shapiq_local/            vendored shapiq
```

## Vendored shapiq

`shapiq_local/` is shapiq 1.5.2.dev2 with additions that the estimators rely on:

- `approximate_given(coalitions, game_values, sampling_weights)` on the regression,
  Monte Carlo, sparse, ProxySHAP and OddSHAP approximators: estimation from coalitions
  that the caller sampled and evaluated. This is what lets the sub-games share one
  batch of model evaluations.
- Kernel and sampling weights computed in log space in the regression approximators,
  so that games with more than about 1,000 players do not overflow.
- Separate timing of the model evaluations and of the whole approximation
  (`runtime_last_approximate_run`).
- The ShaplEIG approximator, imported lazily so that PyTorch is loaded only when it is
  used.
- `shapiq.approximator.sparse.proxyspex`, an import path for ProxySPEX.

shapiq is distributed under the MIT licence (`shapiq_local/LICENSE`).

On macOS, PyTorch and LightGBM each bring their own OpenMP runtime. 
We recommend using `OMP_NUM_THREADS=1` for estimators that use both, such as ShaplEIG estimators run next to the ProxySHAP family.
