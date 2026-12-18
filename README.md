# World Models for Multi-Agent Coordination

**Dartmouth College · COSC 89.34 AI Agents · Team project**  
Alexander Almanza, Jaden Moon, and Arthur Ufongene

Can an agent use prediction errors to recognize a teammate’s strategy? In a two-agent landmark task, we identified the partner’s policy in **458 of 500 episodes (91.6%)** after ten steps. A separate experiment on Minecraft demonstrations tested how shared training data affects agreement between models.

[Teamwork experiment](world_models_ad_hoc_teamwork/README.md) · [Results and limitations](world_models_ad_hoc_teamwork/RESULTS.md) · [MineRL notebooks](world_model_alignment/README.md)

## Recognizing an unfamiliar teammate

Two agents earn a bonus for covering separate landmarks at the same time. We trained two world models with the same observing agent and a different partner policy in each. At test time, we selected the model with the smaller cumulative error in predicting the partner’s relative position.

<p align="center">
  <img src="world_models_ad_hoc_teamwork/outputs/figures/fig1_identification_curve.png" width="650" alt="Partner identification rises from 53.6% at one step to 91.6% at ten and 98.6% at twenty with ego-matched models. The baseline stays close to 50%.">
</p>

Holding the observing agent’s policy fixed during training raised [ten-step accuracy](world_models_ad_hoc_teamwork/outputs/results/crossplay_identification_results.json) from **52.0% to 91.6%**. Chance was 50%.

Did recognition help the team? [Switching policies](world_models_ad_hoc_teamwork/RESULTS.md#policy-switching) after ten steps improved mean return by 2.639 over always using policy A. Always using policy B achieved the highest mean return. Giving both agents the same world model for planning produced no consistent advantage.

## Predicting the same future

We trained pairs of Dreamer-style models on MineRL ObtainDiamond demonstrations. With the same starting state and actions, models trained on identical data disagreed **38.5% less at ten steps** than models trained on disjoint data. The [rollout evaluation](world_model_alignment/06_rollout_evaluation.ipynb) measures agreement between predictions. Agreement on which action to take showed no consistent improvement.

## Project credit

Jaden Moon’s role included planning the training data and computing requirements. He assembled the team’s notebooks, scripts, and recorded results in this repository.
