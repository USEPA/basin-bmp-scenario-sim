# Pair a set of integer levels with the same parameter draws

Use `experiment.parameter_draws` in the evaluation configuration. The runner passes ordinary parameters to the evaluator factory, so the same design works for any formulation accepting the declared names and types.

```yaml
experiment:
  parameter_sets: 6
  replicates: 4
  parameter_draws:
    landscape_seed:
      classification: epistemic
      distribution: crossed
      values: [0, 712]
    response_seed:
      classification: epistemic
      distribution: seed
    bmp_fail_rate:
      classification: epistemic
      distribution: uniform
      low: 0.05
      high: 0.25
```

Here each inventory receives **24 evaluations**. The two landscape IDs are fixed sensitivity levels. The same three response seeds and three failure probabilities appear within each level. The values in this example illustrate the syntax only.

| Parameter set ID | Landscape seed | Other draw index |
|---|---:|---:|
| 1, 2, 3 | 0 | 1, 2, 3 |
| 4, 5, 6 | 712 | 1, 2, 3 |

- `parameter_sets` is the total number of outer combinations. One `crossed` entry may enumerate two or more distinct unsigned 64-bit integers. Its length must divide the total. If it is the only entry, specify exactly one parameter set per level.
- `seed` produces an exact unsigned 64-bit integer derived from the evaluation base seed, the other draw index and the parameter name. This avoids floating-point conversion and accidental rounding. Append levels and increase the total proportionally to preserve existing IDs and sampled parameters.
- Other parameter distributions reuse the same draws within each level. Conditional evaluation seeds still include the full outer ID, inventory and replicate. Only explicitly shared inputs are paired. A change of landscape can coincide with different random failure events. To isolate a landscape effect, turn off those events, average them analytically where justified or check convergence over replicates.
- Inspect `sampled_parameters` in the run manifest for the exact mapping. A designed list of maps does not establish their real-world probabilities. Separate scenario results from statements about likelihood. The standard outer-set variance pools the crossed factor and other draws.
- Workers prepare an evaluator for each outer set. Start with a small grid on large domains. Independent blocks can use separate evaluation base seeds and disjoint map seeds, with paired alternatives within each block.

Existing configurations keep their original streams and output identities.
