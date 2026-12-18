# Partner identification and coordination results

[Experiment guide](README.md) · [Project overview](../README.md) · [Saved measurements](outputs/results/)

In a two-agent landmark task, a world model helped identify which of two policies a partner was using. The practical value of that information depended on the policy the agent would otherwise have used.

## Cross-play

The agents earn a bonus for covering different landmarks simultaneously. We compared pairs using the same policy with pairs using different policies. Higher episode returns are better.

| Pairing | Mean episode return |
| --- | ---: |
| Self-play (A/A and B/B) | −32.965 |
| Cross-play (A/B and B/A) | −36.241 |

The [recorded gap](outputs/results/crossplay_results.json) was 3.276 (p = 0.0004). This comparison measures a cost of mixing the selected policies. Timing, speed, and landmark choice are possible explanations for the gap. The experiment did not separate their effects.

## Partner identification

We held the observing agent on policy A and alternated the partner between A and B over 500 episodes. A model takes both agents’ observations and the observer’s action and predicts the observer’s next observation. It receives no partner action. Each model uses three hidden layers of 256 units with layer normalization.

For each step we computed the Euclidean prediction error on either the full observation or the partner’s relative position (`other_rel`). After K steps we selected the model with the lower cumulative error.

- **Baseline** models use A/A and B/B training pairs, so both agents’ policies vary across models.
- **Ego-matched** models use A/A and A/B pairs, so the observing agent uses the same policy as at test time.

| Steps | Baseline, full | Baseline, relative | Ego-matched, full | Ego-matched, relative |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50.0% | 50.2% | 51.4% | 53.6% |
| 2 | 49.4% | 50.6% | 59.8% | 59.8% |
| 3 | 49.8% | 51.0% | 64.8% | 67.0% |
| 5 | 50.2% | 51.4% | 74.2% | 75.2% |
| 8 | 51.4% | 51.2% | 81.8% | 87.6% |
| 10 | 52.4% | 52.0% | 85.4% | **91.6%** |
| 15 | 53.0% | 53.4% | 93.2% | 97.6% |
| 20 | 53.8% | 54.8% | 96.0% | 98.6% |

With equal numbers of A and B partners, chance accuracy is 50%. At ten steps, using relative position gave 458 correct classifications with ego matching and 260 with the baseline. The [saved counts](outputs/results/crossplay_identification_results.json) label these conditions `cross_pop_rel` and `other_rel`.

## Policy switching

In a separate evaluation, the observing agent started with A. After K steps, it switched to B if the A/B model had lower cumulative relative-position error. The oracle knew the partner’s identity from the start and used the matching policy throughout.

Each condition used 500 episodes. The [saved returns](outputs/results/adaptive_identification_results.json) give the mean and standard deviation across episodes. The final two columns compare each switching condition with Always-A.

| Policy | Mean return ± SD | Gain over Always-A | p vs. Always-A |
| --- | ---: | ---: | ---: |
| Always-A | −36.334 ± 12.7 | — | — |
| Always-B | −32.674 ± 13.3 | — | — |
| Oracle | −33.059 ± 7.8 | — | — |
| Switch after 1 step | −34.559 ± 13.0 | +1.775 | 0.030 |
| Switch after 3 steps | −34.488 ± 12.4 | +1.846 | 0.021 |
| Switch after 5 steps | −34.203 ± 10.4 | +2.130 | 0.004 |
| **Switch after 10 steps** | **−33.695 ± 9.5** | **+2.639** | **0.0002** |
| Switch after 15 steps | −35.251 ± 11.2 | +1.083 | 0.154 |

The best tested switching window left 15 of 25 steps to act. Waiting five more steps improved identification accuracy in the classification experiment, yet mean return fell in the switching experiment.

**The choice of baseline matters.** Always-B had the highest observed mean. The ten-step strategy scored 0.636 below the oracle (p = 0.247). The reported test found no statistically significant difference. Establishing equivalence would require a prespecified margin and an equivalence test.

## Planning with shared models

In the [planning experiment](run_wm_only_agent.py), each agent evaluated action sequences of length H and chose the first action of its preferred sequence. The two agents either used the same model (AA or BB) or used different models (AA and BB). Each condition used 300 episodes.

| Horizon | Both AA | Both BB | Mixed | AA minus mixed | BB minus mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −30.984 ± 15.0 | −31.058 ± 12.8 | −32.029 ± 14.1 | +1.046 | +0.971 |
| 2 | −21.585 ± 18.3 | −15.725 ± 16.9 | −16.710 ± 18.8 | −4.875 | +0.985 |
| 3 | −9.712 ± 21.3 | −1.309 ± 18.4 | −3.320 ± 20.2 | −6.392 | +2.010 |

Sharing a model produced no consistent advantage. At three steps, both agents using AA scored lower than the mixed pair (p = 0.0002). The observed gain for BB was inconclusive (p = 0.204). The [saved planning JSON](outputs/results/wm_only_agent_results.json) contains horizon 3 only. Horizons 1 and 2 come from the original project report.

## Random-policy comparison

The [comparison script](run_simple_spread_contrast.py) uses two random policies in PettingZoo’s `simple_spread_v3`. The project report recorded identification near chance.

| Steps | Full observation | Observation slice `8:12` |
| ---: | ---: | ---: |
| 1 | 48.7% | 48.0% |
| 5 | 49.3% | 48.3% |
| 10 | 50.0% | 47.3% |
| 20 | 48.3% | 49.3% |

The report also recorded a ratio of cross-population to within-population model divergence of 1.01 in this comparison and 152 in the landmark task. These values come from the report. The repository omits the raw comparison JSON. Both the environment and policy type changed, so this comparison cannot isolate the effect of either change.

## Scope of the evidence

- **Policy selection.** The [training script](train_policies.py) selects a pair from four PPO seeds by default, using differences in landmark assignments. The evaluation describes that pair. Generalization to new partners remains open.
- **Initial conditions.** The [identification script](run_crossplay_identification.py) reuses some environment reset seeds from A/A training during evaluation. Actions are stochastic. A stronger test would reserve a disjoint set of initial conditions and train several independent policy pairs.
- **Statistical tests.** The [switching script](run_adaptive_identification.py) reports unadjusted independent-sample t-tests across several windows. Conditions reuse episode seeds. A paired analysis across seeds and independent policy pairs would better quantify uncertainty.
- **Environment mechanics.** The [environment](coord_env.py) includes a separate analytical helper for momentum exchange. The simulator setup in `make_env` does not invoke that helper. The reported differences cannot be attributed to this mechanism.
