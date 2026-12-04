# Adaptive Residual Dosage Final Note

1. Oracle headroom exists but is diagnostic: fixed alpha=1 official is `0.6441`, oracle alpha is `0.6934`, gain `+0.0493`.
2. GT-free selectors recover only part of that headroom. The tuned hybrid reaches `0.6467` with `13` alpha=1-wrong rescues and `0` alpha=1-correct breaks.
3. Alpha-correctable modes are mainly overshoot and under-refinement: oracle rescues `54` overshoot-tagged samples overall, including `52` with `alpha < 1`; it rescues `132` under-refinement-tagged samples overall, including `45` with `alpha > 1`. The tuned hybrid gets `5` / `2` in those directional buckets.
4. Dynamic alpha supports the residual as a calibrated local correction: changing magnitude can repair some over/under-dosed cases, but cannot reliably rewrite the residual direction or the upstream program.
5. Caveat: this is weak correction, not strong steering. The oracle is GT-based and should be read as an upper-bound diagnostic; GT-free selectors use only decoder/internal signals, but their hyperparameters were selected on a 512-sample sensitivity set.
