# Monte Carlo precision for East Fork attainment

Use the [uncertainty helper](../../scripts/east_fork_uncertainty.py) with a complete, equally weighted **inventory × parameter set × replicate** grid. Enter 1 for a hit and 0 for a miss. For the joint decision a hit requires both the target and affordability. Resolve missing costs before computing a joint indicator. A missing cost cannot establish a miss.

The large statistical study evaluates 100 inventories under each of five shared parameter draws, twice per combination. Its 1,000 evaluations per strategy reuse the same inventories and parameter draws. A binomial calculation on 1,000 independent trials would ignore this dependence. The two small fixed studies use three inventories with one fixed parameter set. The stochastic PLET study has three inventories and two parameter sets. See the [experiment and seed rules](../../docs/uncertainty_analysis.md).

## Calculation

1. Average the conditional replicate indicators within each cell. The overall estimate is the mean of the cell means.
2. Draw the inventory IDs with replacement. Independently draw the parameter-set IDs with replacement, using one column draw sequence across all sampled inventories. Cross the sampled rows and columns and keep all replicates together in each selected cell. A single parameter set stays fixed.
3. Summarize the resampled means with the 2.5th and 97.5th percentiles. The defaults use 8,192 bootstrap draws and seed 42. For a paired comparison, first subtract the two signed-integer indicator grids at matching inventory, parameter-set and replicate IDs. Resampling those differences retains the pairing. Check shared implementations and random streams before interpreting such a contrast.

The helper computes the exact standard deviation of this empirical bootstrap distribution as the Monte Carlo standard error (MCSE). Only the percentile limits depend on the bootstrap seed. With \(n\) inventories, \(m\) parameter sets and cell means \(C_{ij}\), let \(G\) denote the grand mean, \(A_i\) and \(B_j\) the row and column means minus \(G\), and \(D_{ij}=C_{ij}-G-A_i-B_j\). The three centered terms are uncorrelated under independent empirical sampling of rows and columns. Thus

\[
\mathrm{MCSE}^2 =
\frac{\operatorname{mean}_i A_i^2}{n}
+ \frac{\operatorname{mean}_j B_j^2}{m}
+ \frac{\operatorname{mean}_{ij} D_{ij}^2}{nm}.
\]

For example, if every inventory succeeds under the same two out of five parameter draws, the estimate is 0.4 and the bootstrap MCSE is \(\sqrt{0.4(0.6)/5}\), about 0.219. Additional copies of these inventories give no information about unobserved parameter draws.

## Interpretation

The calculation assumes exchangeable inventory draws, independent exchangeable parameter draws and cell-specific replicate streams. It measures simulation precision conditional on the model and design. It cannot quantify agreement with observations. The crossed bootstrap can overstate variability from interactions and replicate noise. Sparse independent levels can also miss tails. Treat the five-draw results as exploratory.

| Status | Interpretation |
|---|---|
| `crossed` | Both axes resampled. |
| `fixed_parameter` | Inventories resampled conditional on the sole parameter setting. |
| `few_levels` | MCSE only. A reporting convention withholds percentile limits below five inventories or with two to four random parameter sets. |
| `constant_cells` | All observed cell means agree. Resampling cannot resolve precision, including for all hits or all misses. |
| `single_inventory` | A single inventory provides no information on between-inventory variation. |
| `unresolved_limits` | The sampled percentiles coincide despite a positive MCSE. Both limits are withheld. |

Blank precision fields mean unavailable. Increase independent inventory or parameter draws when those levels limit inference. Extra conditional replicates alone cannot resolve the missing variation.

Run the [small-grid and exact resampling tests](../../scripts/test_east_fork_uncertainty.py) with `python -m pytest scripts/test_east_fork_uncertainty.py`.
