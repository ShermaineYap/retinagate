# Test-retest robustness (exploratory)

400 held-out validation photos, each perturbed once. Four-way decisions compared with the unperturbed photo.

| Perturbation | Median abs. change in P(referable) | 90th percentile | Decision changed | Changed between refer and clear |
|---|---|---|---|---|
| shift 4 px | 0.024 | 0.113 | 10.0% | 0.0% |
| JPEG quality 70 | 0.069 | 0.372 | 33.5% | 0.2% |
| brightness +8% | 0.010 | 0.049 | 5.0% | 0.0% |
| zoom 3% | 0.022 | 0.161 | 11.0% | 0.0% |

Most changes move a photo between a firm answer and *human grader*, which is what the abstention band is for. Changes straight from refer to clear are the ones that matter most.
