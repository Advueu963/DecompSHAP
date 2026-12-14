# Figure scripts

One script per figure of the paper. Every script reads the benchmark results under
`results/` (see [`BENCHMARK.md`](../BENCHMARK.md) for the runs that produce them) and
writes PDF and PNG files to `figures/`. Both locations can be changed on the command
line (`--output DIR`, and `--results-root`, `--summary-csv` or `--shards-root` depending
on the script; see `--help`).

```bash
uv run python paper_plot_scripts/run_all.py                 # all figures
uv run python paper_plot_scripts/plot_NMSE_selection.py     # a single one
```

## Main paper

| Figure | File | Script | Reads |
|---|---|---|---|
| Decomposition example (interaction-graph panel) | `figure1_clip` | `plot_figure1_clip.py` | `results/figure1_clip` |
| Greedy vs. random pivots | `pivot_dominance` | `plot_pivot_dominance.py` | `results/benchmark_interaction_tradeoff`, `results/benchmark_interaction_tradeoff_random` |
| Accuracy against the budget | `budget_nmse_grid`, `budget_nmse_legend` | `plot_NMSE_selection.py` | `results/benchmark_budget_mse`, `results/benchmark_budget_mse_modalities`, `results/benchmark_higher_order_mse/order{3,4}` |
| Accuracy ratio across orders and target rules | `gap_ratio_by_order` | `plot_gap_by_order.py` | `results/benchmark_budget_mse`, `results/benchmark_target_rules` |
| Regime map over players and targets | `regime_map` | `plot_regime_map.py` | `results/benchmark_interaction_tradeoff{,_order3,_order4}` |
| Runtime and memory | `cost_raw_by_order` | `plot_cost_raw_by_order.py` | `results/benchmark_budget_mse`, `results/benchmark_higher_order_mse/order{3,4}` |

The decomposition example in the paper is a hand-assembled diagram; the script draws
the interaction graph shown in it from the output of
`experiments/figure1_clip_selection.py`.

## Appendix

| Figure / table | File | Script | Reads |
|---|---|---|---|
| Sampling-strategy ablation | `strategy_ablation_grid`, `strategy_ablation_legend` | `paper_figures.py` | `results/benchmark_budget_mse` |
| Best sampling strategy per estimator (table) | printed | `experiments/plot/compute_best_strategy.py --latex` | `results/benchmark_budget_mse` |
| Pivot rule per number of targets | `pivot_heatmap` | `plot_pivot_heatmap.py` | `results/benchmark_pivot_heatmap_{greedy,random}` |
| SII accuracy, all datasets, order 2 | `sii_nmse_grid`, `sii_nmse_legend` | `plot_sii_grid.py` | `results/benchmark_budget_mse`, `results/benchmark_budget_mse_modalities` |
| SII accuracy, all datasets, orders 3 and 4 | `sii_nmse_grid_order{3,4}` and legends | `plot_sii_variants_grid.py` | `results/benchmark_higher_order_mse/order{3,4}` |
| Medians behind the accuracy ratio | `gap_by_order_grid` | `plot_gap_by_order.py` | as above |
| Banzhaf interactions, orders 2 to 4 | `banzhaf_nmse_grid`, `banzhaf_nmse_grid_order{3,4}` and legends | `plot_banzhaf_grid.py` | `results/benchmark_banzhaf_mse`, `results/benchmark_banzhaf_mse_modalities`, `results/benchmark_banzhaf_mse_order{3,4}` |

## Shared modules

| Module | Content |
|---|---|
| `experiments/plot/plot_style.py` | Font, line widths and tick style |
| `experiments/plot/plot_budget_mse.py` | Method labels, colours and order; the best sampling strategy of every Decomp estimator (`BEST_STRATEGY`); summary loading |
| `plot_NMSE_selection.py` | Panel drawing used by all accuracy grids |
| `plot_sii_grid.py` | Grid and legend layout of the appendix accuracy figures |

The accuracy figures draw each Decomp estimator at one sampling strategy,
`BEST_STRATEGY`. After a new run of the order-2 benchmark with all strategies,
`experiments/plot/compute_best_strategy.py --check` reports whether that table still
matches the data.

The figures use the Fira Sans font; without it matplotlib falls back to its default
sans-serif font.
