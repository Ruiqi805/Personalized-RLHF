# PRISM results

## Policy validation · Tables 8 and 9

Each policy answered the same 20 questions, one per validation user. Base is the frozen Qwen3.5-0.8B policy. Answers used greedy decoding with a 2,048-token cap. Qwen3.8-Flash served as the judge across the three grading protocols.

| Step | GRPG reward ↑ | Four-dimension mean ↑ | MIPO mean ↑ | P-GenRM win rate ↑ |
|---|---:|---:|---:|---:|
| Base | 5.593 | 2.938 | 2.300 | 50.0% |
| 1 | 5.533 | 2.700 | 2.067 | 37.5% |
| 3 | 5.498 | 2.925 | 2.158 | 50.0% |
| 5 | 5.596 | 2.838 | 2.183 | 35.0% |
| 10 | 6.070 | 2.950 | 2.467 | 47.5% |
| 20 | 6.211 | 3.075 | **2.542** | **67.5%** |
| 25 | 6.293 | 2.700 | 2.333 | 55.0% |
| 40 | 6.316 | 3.013 | 2.242 | 55.0% |
| 60 | **6.472** | **3.238** | 2.383 | 50.0% |
| 80 | 6.439 | 2.838 | 2.242 | 42.5% |
| 100 | 6.398 | **3.238** | 2.392 | 57.5% |

Bold marks all column maxima across the policies shown. The four dimensions are correctness, relevance, personalization and clarity. The four-dimension and MIPO-style means use a 1–5 scale. The scalar reward has its own scale.

- **Four-dimension judge.** Candidates were blinded and randomized within each question. Identical answers shared a grade. The [complete grading run](pilot.json) also contains step 78. We retain that candidate during joint grading to preserve the comparison set and display the 11 rows reported in the meeting.
- **MIPO-style grading.** Infer criteria from history before scoring candidates. Average the scores over criteria within each answer, then over users.
- **P-GenRM prompt.** Use only the first history pair for judging, leaving the generation prompt unchanged. Compare each trained policy to Base in both answer orders. Count identical answers and opposing decisions as ties worth half a win. The Base row indicates parity. Step 78 was excluded from this protocol.

The scalar reward peaked at step 60. The four-dimension mean tied at steps 60 and 100. Step 20 had the highest MIPO mean and P-GenRM win rate, with 11 wins, 5 ties and 4 losses. Its paired user-bootstrap 95% interval was 50–85% (20,000 resamples). The interval includes parity. These are exploratory checkpoint comparisons on validation users.

## Judge validation · Human choices

The judge predicted a choice for the same 22 held-out comparisons from 11 PRISM training users at each history length. The history and target conversations for each user were disjoint. The two candidate orders were combined with half credit for ties.

| Labeled history pairs per user | 0 | 1 | 2 | 3 | 4 | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Accuracy ↑ | **68.18%** | 63.64% | 61.36% | **65.91%** | 61.36% | 56.82% | 61.36% | 54.55% | 63.64% |

Bold marks the best accuracy overall and the best among settings with at least one history pair. The [aggregate results](evaluation.json) include the checkpoint scores, pairwise counts and history-size results.

## Reward model check

The frozen grouped NPMLE model uses one history question per trial. The following accuracy figures describe preference prediction, separately from the policy and judge evaluations.

| Split | Users | Eligible pairs | Predictive accuracy ↑ | Scalar accuracy ↑ | Log loss ↓ |
|---|---:|---:|---:|---:|---:|
| Validation | 65 | 1,461 | 55.32% | 55.27% | 0.68237 |
| Test | 376 | 8,540 | 57.04% | 57.05% | 0.67583 |

Trials exclude targets from the history conversation or an identical context. Results are averaged within history trials and then within and across users. The two splits have different users and are reported separately.
