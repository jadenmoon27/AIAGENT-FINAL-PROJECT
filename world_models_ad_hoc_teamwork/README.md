# Partner identification in ad hoc teamwork

[Project overview](../README.md) · [Results and limitations](RESULTS.md) · [Saved measurements](outputs/results/) · [Figures](outputs/figures/)

Two agents have 25 steps to cover two landmarks. An agent starts with policy A and encounters a partner using either A or B. Can it identify the partner quickly enough to choose a compatible policy?

At ten steps, the agent identified the partner correctly in **458 of 500 episodes**. Switching based on that prediction improved mean return over always using A. Always using B gave the highest mean return in this evaluation.

## Task and model

<p align="center">
  <img src="outputs/figures/env_screenshot.png" width="300" alt="Two agents moving toward separate landmarks in the coordination environment.">
</p>

The [PettingZoo environment](coord_env.py) rewards the agents for reaching different landmarks simultaneously. Both agents must come within 0.3 units of their assigned landmark to earn the bonus. Each agent can move in four directions or stay still.

A [world model](train_world_models.py) predicts the observing agent’s next ten-dimensional observation from both current observations and the observing agent’s action. The partner’s action is hidden. The last two predicted coordinates give the partner’s relative position.

## Why hold one policy fixed?

A baseline compares models trained on pairs A/A and B/B. Both agents’ policies change between training sets. Our **ego-matched** comparison uses A/A and A/B, so the observing agent always uses A. We predict the partner’s identity by selecting the model with the lower cumulative prediction error.

<p align="center">
  <img src="outputs/figures/ego_matching_diagram.png" width="700" alt="The baseline changes both policies between training sets. Ego matching keeps the observer on policy A and varies the partner.">
</p>

## Inspect the results without training

The [identification counts](outputs/results/crossplay_identification_results.json) and [policy returns](outputs/results/adaptive_identification_results.json) are included. Run these commands from this directory in a Python environment to regenerate the four numbered plots. The script overwrites the corresponding PNGs and PDFs in `outputs/figures/`.

```bash
python -m pip install numpy matplotlib
python make_figures.py
```

Figures 1–3 use the saved JSON files. The script includes fixed annotations, sample counts, and comparison values for figure 4. Review those constants before plotting a new run. The [results tables](RESULTS.md) distinguish the observation features used in each comparison.

## Run the experiments

Use a fresh Python 3.10 environment. The code imports `pettingzoo.mpe` from the PettingZoo 1.24 series used for the project. The saved results are included, and the commands below generate new policies, trajectories, and world models. Run in a separate copy to preserve the original results.

```bash
python -m pip install -r requirements.txt "pettingzoo[mpe]==1.24.*"
python train_policies.py
python collect_trajectories.py
python train_world_models.py
python run_crossplay_experiment.py
python run_crossplay_identification.py
python run_adaptive_identification.py
python run_wm_only_agent.py
python run_simple_spread_contrast.py
```

| Stage | What to look for |
| --- | --- |
| [Policy training](train_policies.py) | Four PPO seeds by default. The script selects two policies by their landmark assignment differences and saves them as A and B in `outputs/policies/`. |
| [Trajectory collection](collect_trajectories.py) and [model training](train_world_models.py) | Self-play trajectories in `outputs/trajectories/` and the two baseline models in `outputs/world_models/`. |
| [Cross-play](run_crossplay_experiment.py) | Returns for same-policy and mixed-policy pairs. |
| [Identification](run_crossplay_identification.py) | The script trains AA, AB, BB, and BA models and records correct predictions by observation window. Run this before switching or planning. |
| [Switching](run_adaptive_identification.py) and [planning](run_wm_only_agent.py) | Episode returns in `outputs/results/` for two ways of using the models. |
| [Random-policy comparison](run_simple_spread_contrast.py) | An independent experiment in `simple_spread_v3` with outputs under `outputs/simple_spread/`. |

The scripts sample actions and train new models, so results can vary across runs. The [evaluation notes](RESULTS.md#scope-of-the-evidence) explain the policy selection and seed reuse.
