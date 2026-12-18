# World model alignment on MineRL

[Project overview](../README.md) · [Rollout evaluation](06_rollout_evaluation.ipynb) · [Saved plots and tables](09_generate_plots_and_tables.ipynb)

How much do two models agree about the future when they learn from different demonstrations? We trained pairs of Dreamer-style recurrent state-space models on MineRL ObtainDiamond. For each of three seeds, we fixed model A’s 12 training shards and varied how many of those shards model B shared. The five overlap levels were 0%, 25%, 50%, 75%, and 100%.

## What changed with overlap

Both models received the same initial state and action sequence. At each horizon, we measured the mean squared difference between their predicted 28-dimensional normalized states. The table shows the two endpoints of the sweep, averaged across seeds. Reductions use the unrounded means.

| Steps ahead | No shared shards | All shards shared | Reduction in disagreement |
| ---: | ---: | ---: | ---: |
| 1 | 0.280 | 0.142 | 49.2% |
| 2 | 0.373 | 0.210 | 43.7% |
| 5 | 0.401 | 0.239 | 40.4% |
| 10 | 0.410 | 0.252 | 38.5% |
| 20 | 0.420 | 0.265 | 36.9% |

At ten steps, disagreement on background transitions fell from 0.410 to 0.253. On reward-bearing transitions, it fell from 0.094 to 0.071. The [evaluation notebook](06_rollout_evaluation.ipynb) also reports each model’s error against the observed state, since two models can agree on an inaccurate prediction.

**Action selection.** We separately measured how often the two models chose the same candidate action. Mean agreement ranged from 16.2% to 24.6% across overlap levels, with no consistent increase. These demonstrations let us compare predictions and action choices. Measuring team performance requires an [interactive task](../world_models_ad_hoc_teamwork/README.md).

**Fine-tuning.** Starting with disjoint training data, we fine-tuned model B on shared calibration sequences. The smallest ten-step disagreement in this sweep occurred at 5,000 sequences.

| Calibration sequences | 0 | 2,000 | 5,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: |
| Ten-step disagreement | 0.410 | 0.392 | 0.383 | 0.385 |

## Reading and running the notebooks

The notebooks include saved outputs. Open [notebook 09](09_generate_plots_and_tables.ipynb) to inspect the plots without training the models.

A full run requires the original preprocessed demonstrations and storage for checkpoints. The repository omits both. The notebooks expect 30 `shard_*.npz` files with fields `obs` (20 values per step), `mainhand` (8), `action` (15), `reward`, and `done`. Notebook 01 shows an example. The repository starts with these shards and omits the raw-data conversion step.

Use a Google Colab runtime with NumPy, PyTorch, Matplotlib, pandas, and tqdm. Mount Drive and set the project paths in each notebook to the same writable directory. The default root is `/content/drive/MyDrive/AIAGENT_FINAL`, with data in `obtain_diamond_v3_fixdone/`. Notebook 05 assumes Drive is already mounted. Keep the generated sequence indices, checkpoints, and metrics between stages.

| Order | Notebook | Purpose |
| ---: | --- | --- |
| 01 | [Dataset exploration](01_dataset_exploration.ipynb) | Inspect fields, shards, and episode boundaries |
| 02 | [Sequence builder](02_sequence_dataset_builder.ipynb) | Split shards and index training and evaluation sequences |
| 03 | [Baseline world model](03_train_baseline_world_model.ipynb) | Train a multilayer perceptron |
| 04 | [Recurrent world model](04_train_rssm_dreamer_world_model.ipynb) | Train and evaluate the Dreamer-style model |
| 05 | [Overlap sweep](05_alignment_experiment_sweep.ipynb) | Train pairs across five overlap levels and three seeds |
| 06 | [Rollout evaluation](06_rollout_evaluation.ipynb) | Compare model predictions with each other and with observations |
| 07 | [Action agreement](07_coordination_proxy_analysis.ipynb) | Compare candidate action choices |
| 08 | [Fine-tuning](08_alignment_repair_experiment.ipynb) | Evaluate shared calibration data |
| 09 | [Plots and tables](09_generate_plots_and_tables.ipynb) | Summarize the saved metrics |
