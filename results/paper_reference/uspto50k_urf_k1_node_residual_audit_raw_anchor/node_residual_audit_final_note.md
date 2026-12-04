# Node Residual Audit Final Note

## Scope

- Trusted evidence: original USPTO-50K H5 tensors, official eval labels/proxy rows from the repo eval path, and frozen checkpoint inference only.

- Visualization examples are illustrative and are not used as core evidence.

- Token-level `parallel/perp` uses the existing global endpoint target-aligned projection from prior readouts; no new inconsistent atom-wise decomposition was introduced.

## Main Numbers

| retro metric | ΔH_perp | ΔH_parallel | ΔH_total |
| --- | --- | --- | --- |
| center mass ratio | 0.325 | 0.492 | 0.407 |
| center AUROC | 0.991 | 0.989 | 0.994 |
| center AUPRC | 0.952 | 0.983 | 0.978 |
| top-3 center hit | 0.988 | 1.000 | 0.989 |

## Answers

1. Large ΔH_perp nodes are enriched around reaction-center/edit atoms in the trusted H5 audit.

2. ΔH_perp is more local by mass concentration: retro center mass is `0.325` vs parallel `0.492`. It is not uniformly better on every ranking metric: retro top-3 center hit is `0.988` for perp vs `1.000` for parallel, and AUPRC is `0.952` vs `0.983`.

3. The node maps explain Smid -> S1 as a local refinement audit when high residual mass overlaps edit atoms; cards list the exact top residual atoms and whether they are formed/broken/edit atoms.

4. Wrong samples are evaluated through residual entropy, off-center mass, and mislocalized residual score. The strongest uncertainty features are:

| feature | AUROC | AUPRC |
| --- | --- | --- |
| perp_norm_mean | 0.580 | 0.431 |
| total_norm_mean | 0.572 | 0.425 |
| perp_broken_atom_mass_ratio | 0.572 | 0.425 |
| perp_norm_sum | 0.566 | 0.416 |
| perp_norm_max | 0.566 | 0.420 |

5. Node-level residual geometry is a moderate internal uncertainty signal. Single features are weak-to-moderate, while the multifeature node-geometry classifier improves over graph size/class baselines:

| model | estimator | AUROC | AUPRC |
| --- | --- | --- | --- |
| baseline_size_class | logistic | 0.548 | 0.413 |
| baseline_size_class | ridge | 0.548 | 0.413 |
| node_geometry | logistic | 0.670 | 0.524 |
| node_geometry | ridge | 0.670 | 0.524 |

6. Chemistry-facing value: it shows where the model placed its final local update mass, whether those atoms coincide with H5 bond edits, and whether a prediction looks suspicious because residual mass is diffuse or off-center.

## Cautious Conclusion
ΔH_perp contains node-level reaction-center signal, but localization is not clean enough to treat every heatmap as a chemistry-facing explanation without uncertainty qualifiers.