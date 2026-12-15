"""Render model-independent decision-report graphics without rerunning science."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from basin_bmp_sim.common.json_io import decode_json, write_json
from basin_bmp_sim.common.paths import validate_output_paths
from basin_bmp_sim.common.validation import finite
from basin_bmp_sim.config.analysis import PLOT_KINDS as KINDS

_COMPONENTS = {'between_parameter_sets': 'Parameter sets', 'between_inventories': 'Inventories',
               'parameter_inventory_interaction': 'Interaction', 'within_combination': 'Within combination'}
_FACTOR_COMPONENTS = {
    'between_inventories': 'Inventory',
    'between_factor': 'Factor',
    'between_response': 'Response set',
    'factor_inventory_interaction': 'Factor × inventory',
    'response_inventory_interaction': 'Response × inventory',
    'factor_response_interaction': 'Factor × response',
    'factor_response_inventory_interaction': 'Factor × response × inventory',
    'within_combination': 'Within combination',
}


def _path_response(path, name, location, quantity, grid):
    """Select a signed path or normalize its benefit with an explicit denominator.

    Parameters
    ----------
    path : dict
        Saved original-order path with changes, paired baselines and optional
        model-provided reference values.
    name : str
        Declared metric name.
    location : str
        Declared spatial support identifier.
    quantity : str
        Change, absolute benefit, percent baseline, target or named reference.
    grid : dict or None
        Response-grid declaration providing favorable direction and denominator
        choices; None is permitted for signed changes only.

    Returns
    -------
    list of float or None
        Finite response coordinates in the original placement order, or None
        when the requested positive denominator is unavailable.
    """
    values = [finite(value, 'trajectory response') for value in path['changes'][name][location]]
    if quantity == 'change':
        return values
    sign = -1 if grid['direction'] == 'decrease' else 1
    values = [sign * value for value in values]
    if quantity == 'absolute':
        return values
    if quantity == 'percent_baseline':
        denominator = path['baseline'][name][location]
    elif quantity == 'percent_target':
        denominator = grid['target_magnitude']
    else:
        denominator = path['reference_values'].get(name, {}).get(location, {}).get(grid['reference'])
    if denominator is None or finite(denominator, 'trajectory denominator') <= 0:
        return None
    return [finite(100 * value / denominator, 'normalized trajectory response') for value in values]


def plot_report(report_path, output_dir, *, kinds=None, metric=None, location=None):
    """Create SVGs from a completed analysis report; return a plot index path.

    Plotting is optional and deliberately outside simulation/checkpoint state.
    No missing data are imputed; figures identify the estimand and sample.

    Parameters
    ----------
    report_path : str or pathlib.Path
        Path to a completed decision report JSON file.
    output_dir : str or pathlib.Path
        Directory in which this operation writes its generated artifacts.
    kinds : sequence of str or None
        Selected plot families, or None for every applicable family.
    metric : str or None
        Restrict plots to this declared metric; None allows every metric.
    location : str or None
        Restrict plots to this declared location; None allows every
        location.

    Returns
    -------
    pathlib.Path
        Published plot-index path containing generated and skipped plot
        metadata and a digest of each final SVG file.
    """
    source = Path(report_path).resolve(strict=True)
    out = Path(output_dir).resolve()
    validate_output_paths([out], [source, Path(__file__).resolve().parents[2]])
    if out.exists():
        raise ValueError('Plot output directory must be new')
    raw = source.read_bytes()
    report = decode_json(raw)
    if report.get('kind') != 'bmp_inventory_decision_report' or report.get('schema_version') != 1:
        raise ValueError('Expected an independent strategy decision report')
    kinds = set(KINDS if kinds is None else kinds)
    if not kinds <= set(KINDS):
        raise ValueError('Unknown plot kind')
    # Import lazily; generation, evaluation and analysis remain dependency-light.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_svg import FigureCanvasSVG
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    import numpy as np

    rows = report['strategies']
    out.mkdir(parents=True)
    index = []
    skipped = []

    def skip(kind, reason, **details):
        """Record why a plot family could not be generated.

        Parameters
        ----------
        kind : str
            Plot family identifier recorded in the figure index.
        reason : str
            Explanation recorded when a requested plot cannot be generated.
        **details : object
            Additional provenance or selection fields stored in this plot-index
            entry.
        """
        skipped.append(dict(kind=kind, reason=reason, **details))

    def selected(name, loc):
        """Check whether a metric/location passes the requested plot filters.

        Parameters
        ----------
        name : str
            Declared metric name selected from the strategy response schema.
        loc : str
            Declared spatial support identifier for the selected metric.

        Returns
        -------
        bool
            Whether the response passes both optional plot selectors.
        """
        return (metric is None or name == metric) and (location is None or loc == location)

    def unit(row, name):
        """Read a metric unit from the strategy declarations.

        Parameters
        ----------
        row : dict
            One verified scientific evaluation or strategy-summary record.
        name : str
            Declared metric name selected from the strategy response schema.

        Returns
        -------
        str
            Unit declared for the selected metric.
        """
        return next(m['unit'] for m in row['metrics_schema'] if m['name'] == name)

    def figure():
        """Create a standard Matplotlib figure and axes.

        Returns
        -------
        tuple
            New Matplotlib figure and axes objects.
        """
        fig = Figure(figsize=(7.5, 4.7), layout='constrained')
        FigureCanvasSVG(fig)
        return fig, fig.subplots()

    def save(fig, ax, kind, title, xlabel, ylabel, **details):
        """Publish a labeled SVG and append its provenance to the plot index.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Figure object to publish and close.
        ax : matplotlib.axes.Axes
            Axes object receiving labels and styling.
        kind : str
            Plot family identifier recorded in the figure index.
        title : str
            Human-readable figure title.
        xlabel : str
            Horizontal-axis label.
        ylabel : str
            Vertical-axis label.
        **details : object
            Additional provenance or selection fields stored in this plot-index
            entry.
        """
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if 'USD' in xlabel:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'${v/1e6:g}M' if abs(v) >= 1e6 else f'${v/1000:g}k' if abs(v) >= 1000 else f'${v:g}'))
        if ylabel in ('Empirical attainment fraction', 'Observed fraction', 'Fraction in bin'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='x' if 'crossed_factor' in details else 'both', alpha=.18)
        filename = f'{len(index)+1:04d}_{kind}.svg'
        fig.savefig(out / filename, format='svg', metadata={'Date': None})
        fig.clear()
        index.append(dict(file=filename, sha256=sha256((out / filename).read_bytes()).hexdigest(),
                          kind=kind, title=title, **details))

    def label(name, loc, q, u):
        """Format a response label with its metric, location and units.

        Parameters
        ----------
        name : str
            Declared metric name selected from the strategy response schema.
        loc : str
            Declared spatial support identifier for the selected metric.
        q : str
            Metric quantity displayed on the vertical axis.
        u : str
            Scientific unit label for the plotted response.

        Returns
        -------
        str
            Readable response-axis label.
        """
        return f'{name} / {loc} — {q} ({u})'

    for row in rows:
        strategy = row['name']
        tr = row.get('trajectories')
        if tr:
            meaning = {'sequential_model_states': 'sequential response',
                       'attributed_changes': 'attributed response', 'mixed': 'mixed response'}[tr['semantics']]
            if 'trajectory' in kinds and tr['sample']:
                first = tr['sample'][0]['changes']
                grids = {(grid['metric'], grid['location']): grid for grid in tr.get('response_grids', [])}
                for name, locations in first.items():
                    for loc in locations:
                        if not selected(name, loc):
                            continue
                        grid = grids.get((name, loc))
                        quantities = ['change'] if grid is None else ['absolute', 'percent_baseline']
                        if grid is not None and grid['target_magnitude'] is not None:
                            quantities.append('percent_target')
                        if grid is not None and grid.get('reference') is not None:
                            quantities.append('percent_reference')
                        benefit = 'Reduction' if grid is not None and grid['direction'] == 'decrease' else 'Increase'
                        reference_label = 'supplied outlet mean' if grid is not None and grid.get('reference') == 'outlet_mean' else (grid or {}).get('reference')
                        for axis in ('count', 'cost'):
                            for quantity in quantities:
                                paths = []
                                for path in tr['sample']:
                                    if axis == 'cost' and None in path['cost_usd']:
                                        continue
                                    response = _path_response(path, name, loc, quantity, grid)
                                    if response is not None:
                                        paths.append((path, response))
                                if not paths:
                                    skip('trajectory', 'No paths with the required costs and positive denominator',
                                         strategy=strategy, metric=name, location=loc, axis=axis, quantity=quantity)
                                    continue
                                fig, ax = figure()
                                for path, response in paths:
                                    x = range(len(response)) if axis == 'count' else [finite(value, 'trajectory cost') for value in path['cost_usd']]
                                    ax.plot(x, response, alpha=.55)
                                ax.axhline(0, color='gray', linewidth=.7)
                                if quantity == 'percent_target':
                                    ax.axhline(100, color='gray', linestyle='--', linewidth=.7)
                                ylabel = {'change': label(name, loc, 'change', unit(row, name)),
                                          'absolute': f'{benefit} ({unit(row, name)})',
                                          'percent_baseline': f'{benefit} (% of paired baseline)',
                                          'percent_target': f'{benefit} (% of target)',
                                          'percent_reference': f'{benefit} (% of {reference_label})'}[quantity]
                                save(fig, ax, 'trajectory', f'{strategy}: {meaning} ({len(paths)} paths)',
                                     'BMP count' if axis == 'count' else 'Cumulative implementation cost (USD)',
                                     ylabel, strategy=strategy, metric=name, location=loc, axis=axis, quantity=quantity,
                                     reference=grid.get('reference') if grid is not None and quantity == 'percent_reference' else None,
                                     interpretation=tr['interpretation'],
                                     sample_selection='All evaluations' if tr['history'] == 'all' else 'Earliest evaluation IDs, not a random sample')
        for grid in (tr or {}).get('response_grids', []):
            name, loc = grid['metric'], grid['location']
            if not selected(name, loc):
                continue
            benefit = 'Reduction' if grid['direction'] == 'decrease' else 'Increase'
            if 'envelope' in kinds:
                for axis, data in grid['axes'].items():
                    for q, points in data['responses'].items():
                        if not any(p['quantiles'] is not None for p in points):
                            skip('envelope', 'No defined values', strategy=strategy, metric=name, location=loc, quantity=q, axis=axis)
                            continue
                        fig, ax = figure()
                        x = data['x']
                        y = np.asarray([p['quantiles'] if p['quantiles'] is not None else [np.nan]*5 for p in points])
                        ax.fill_between(x, y[:,0], y[:,4], alpha=.15, color='C0', label='5th–95th percentile')
                        ax.fill_between(x, y[:,1], y[:,3], alpha=.28, color='C0', label='25th–75th percentile')
                        ax.plot(x, y[:,2], color='C0', label='Median', marker='.' if len(x) < 8 else None)
                        if q == 'percent_target':
                            ax.axhline(100, linestyle='--', color='gray', label='Specified change target')
                        ax.legend(loc='best', fontsize='small')
                        reference_label = 'supplied outlet mean' if grid.get('reference') == 'outlet_mean' else grid.get('reference')
                        ylabel = {'absolute': f'{benefit} ({unit(row,name)})', 'percent_baseline': f'{benefit} (% of paired baseline)',
                                  'percent_target': f'{benefit} (% of target)', 'percent_reference': f'{benefit} (% of {reference_label})'}[q]
                        n_min = min(p['n_sample'] for p in points)
                        n_max = max(p['n_sample'] for p in points)
                        counts = f'{n_min}' if n_min == n_max else f'{n_min}–{n_max}'
                        save(fig, ax, 'envelope', f'{strategy}: {meaning} {name} / {loc}\n{grid["envelope_method"]} (n={counts}/{grid["n_evaluations"]})',
                             'BMP count (completed paths held at final value)' if axis == 'count' else 'Budget (USD; last affordable prefix)', ylabel,
                             strategy=strategy, metric=name, location=loc, axis=axis, quantity=q, method=grid['envelope_method'],
                             reference=grid.get('reference') if q == 'percent_reference' else None,
                             interpretation=tr['interpretation']+' Percentile bands describe outcome variability, not confidence intervals.',
                             point_counts=[{k:p[k] for k in ('n_valid','n_sample')} for p in points])
            thresholds = grid['thresholds_percent']
            if thresholds:
                budgets = grid['axes']['cost']['x']
                lower = np.array([[p['fraction_lower'] for p in cells] for cells in grid['budget_attainment']])
                upper = np.array([[p['fraction_upper'] for p in cells] for cells in grid['budget_attainment']])
                if 'threshold' in kinds:
                    fig, ax = figure()
                    # Select a few representative budget levels for legibility; heatmap shows all.
                    for j in np.unique(np.linspace(0,len(budgets)-1,min(6,len(budgets)),dtype=int)):
                        line, = ax.plot(thresholds, lower[j], marker='.', label=f'${budgets[j]:,.0f}')
                        if np.any(upper[j] != lower[j]):
                            ax.fill_between(thresholds, lower[j], upper[j], color=line.get_color(), alpha=.15)
                    ax.legend(title='Budget', fontsize='small')
                    ax.set_ylim(-.03,1.03)
                    save(fig, ax, 'threshold', f'{strategy}: {name} / {loc} attainment along saved order',
                         f'Required {benefit.lower()} (% of paired baseline)', 'Empirical attainment fraction', strategy=strategy, metric=name, location=loc,
                         interpretation=tr['interpretation'] + ' All evaluations; shading bounds undefined cost or baseline, not confidence intervals.')
                if 'heatmap' in kinds:
                    fig, ax = figure()
                    im = ax.imshow(lower.T, origin='lower', aspect='auto', vmin=0, vmax=1, cmap='viridis')
                    fig.colorbar(im, ax=ax, format=PercentFormatter(1), label='Empirical attainment (lower bound)' if np.any(upper != lower) else 'Empirical attainment fraction')
                    ax.set_xticks(range(len(budgets)), [f'${b:,.0f}' for b in budgets], rotation=40, ha='right')
                    ax.set_yticks(range(len(thresholds)), [f'{t:g}%' for t in thresholds])
                    if len(budgets)*len(thresholds) <= 100:
                        for j,b in enumerate(budgets):
                            for k,t in enumerate(thresholds):
                                lo, hi = lower[j,k], upper[j,k]
                                txt = f'{lo:.0%}' if lo == hi else f'{lo:.0%}–{hi:.0%}'
                                ax.text(j,k,txt,ha='center',va='center',fontsize=7,color='white' if lo < .55 else 'black')
                    save(fig, ax, 'heatmap', f'{strategy}: {name} / {loc} attainment along saved order',
                         'Implementation budget (discrete grid)', f'Required {benefit.lower()} (% of paired baseline)', strategy=strategy, metric=name, location=loc,
                         interpretation=tr['interpretation'] + ' All evaluations; cells show empirical fractions or bounds for undefined cost/baseline.', bounds=grid['budget_attainment'])
        if 'distribution' in kinds:
            for name, locations in row.get('distributions', {}).items():
                for loc, quantities in locations.items():
                    if not selected(name, loc):
                        continue
                    for q, h in quantities.items():
                        edges, counts = h['edges'], h['counts']
                        if edges[0] == edges[-1]:
                            skip('distribution', 'Constant retained observations; no distribution to plot', strategy=strategy, metric=name, location=loc, quantity=q, value=edges[0], sample_size=h['sample_size'], method=h['method'])
                            continue
                        fig, ax = figure()
                        small = 'observations' in h
                        if small:
                            values, frequencies = np.unique(h['observations'], return_counts=True)
                            ax.scatter(values, frequencies/h['sample_size'])
                        else:
                            ax.stairs(np.asarray(counts)/h['sample_size'], edges, fill=True, alpha=.55)
                        for t in report.get('targets', []):
                            if (t['metric'], t['location'], t['quantity']) == (name, loc, q):
                                ax.axvline(t['threshold'], linestyle='--', label=t['name'])
                        if ax.get_legend_handles_labels()[0]:
                            ax.legend()
                        save(fig, ax, 'distribution', f'{strategy}: {h["method"]} {"observations" if small else "histogram"} (n={h["sample_size"]})',
                             label(name, loc, q, unit(row, name)), 'Observed fraction' if small else 'Fraction in bin', strategy=strategy,
                             metric=name, location=loc, quantity=q, histogram_method=h['method'])
        if 'variance' in kinds:
            for name, locations in row.get('uncertainty_metrics', row.get('metrics', {})).items():
                for loc, quantities in locations.items():
                    if not selected(name, loc):
                        continue
                    for q, stats in quantities.items():
                        if 'variance' not in stats:
                            continue
                        components = stats['variance']['components']
                        total = sum(components.values())
                        if total <= 0:
                            skip('variance', 'Zero total descriptive variance', strategy=strategy, metric=name, location=loc, quantity=q)
                            continue
                        fig, ax = figure()
                        split = stats.get('crossed_factor_variance')
                        if split:
                            shares = [100 * split['fractions'][key] for key in _FACTOR_COMPONENTS]
                            ax.set_axisbelow(True)
                            bars = ax.barh(list(_FACTOR_COMPONENTS.values()), shares)
                            ax.invert_yaxis()
                            ax.bar_label(bars, fmt='%.1f%%', padding=3)
                            ax.set_xlim(0, 115)
                            ax.set_xticks(range(0, 101, 20))
                            save(fig, ax, 'variance', f'{strategy} · {label(name, loc, q, unit(row, name))}\n'
                                 f"Factor = {split['factor']} ({split['levels']} levels × "
                                 f"{split['response_sets']} response sets)",
                                 'Share of total variance (%)', '', strategy=strategy,
                                 metric=name, location=loc, quantity=q, crossed_factor=split['factor'])
                            continue
                        ax.bar([_COMPONENTS[k] for k in components], [100*v/total for v in components.values()])
                        ax.set_ylim(0,105)
                        ax.tick_params(axis='x', labelrotation=20)
                        save(fig, ax, 'variance', f'{strategy}: descriptive variance shares ({len(row.get("decisions_by_parameter_set", {}))} parameter sets)',
                             label(name, loc, q, unit(row, name)), 'Share of total variance (%)',
                             strategy=strategy, metric=name, location=loc, quantity=q)
        if 'conditional' in kinds:
            conditional = row.get('decisions_by_parameter_set', {})
            for t in report.get('targets', []):
                if not conditional or not selected(t['metric'], t['location']):
                    continue
                ids = sorted(conditional, key=int)
                values = [conditional[i]['targets'][t['name']]['fraction_lower'] for i in ids]
                if len(ids) < 2 or all(v == values[0] for v in values):
                    skip('conditional', 'Parameter sets do not discriminate attainment', strategy=strategy, target=t, fractions=values)
                    continue
                fig, ax = figure()
                draws = row.get('sampled_parameters') or row.get('experiment', {}).get('sampled_parameters', {})
                keysets = [set(draws.get(i, {})) for i in ids]
                single = len(keysets[0]) == 1 and all(k == keysets[0] for k in keysets)
                param = next(iter(keysets[0])) if single else None
                if single and all(isinstance(draws[i][param], (int, float)) and not isinstance(draws[i][param], bool) for i in ids):
                    x = [draws[i][param] for i in ids]
                    ax.scatter(x, values)
                    xlabel = f'Sampled {param}'
                else:
                    ax.bar(ids, values)
                    xlabel = 'Parameter set ID'
                ax.set_ylim(-.03, 1.05)
                save(fig, ax, 'conditional', f'{strategy}: {t["name"]} by parameter set',
                     xlabel, 'Empirical attainment fraction', strategy=strategy, target=t,
                     evaluations_per_set={i:conditional[i]['n_evaluations'] for i in ids})

    if 'budget' in kinds:
        import json
        grouped = {}
        for row in rows:
            tr = row.get('trajectories')
            if not tr or not tr['budgets_usd']:
                continue
            for target in tr['targets']:
                if selected(target['metric'], target['location']):
                    grouped.setdefault(json.dumps(target, sort_keys=True), []).append((row, tr, target))
        for group in grouped.values():
            fig, ax = figure()
            for row, tr, target in group:
                bounds = tr['budget_attainment'][target['name']]
                x = tr['budgets_usd']
                lo, hi = ([r[k] for r in bounds] for k in ('fraction_lower', 'fraction_upper'))
                line, = ax.plot(x, lo, marker='o', label=row['name'])
                if hi != lo:
                    ax.fill_between(x, lo, hi, color=line.get_color(), alpha=.2)
            ax.legend()
            ax.set_ylim(-.03, 1.03)
            save(fig, ax, 'budget', f'{target["name"]}: attainment along saved order',
                 'Budget (USD)', 'Empirical attainment fraction', target=target,
                 strategies=[r['name'] for r, _, _ in group],
                 interpretation='Each strategy follows its saved original order. Shading shows unknown-cost bounds, not confidence intervals.',
                 path_semantics=[dict(strategy=r['name'], semantics=t['semantics'], interpretation=t['interpretation']) for r, t, _ in group],
                 non_discriminating_strategies=[r['name'] for r, tr, t in group if all(v['fraction_lower'] == v['fraction_upper'] == tr['budget_attainment'][t['name']][0]['fraction_lower'] for v in tr['budget_attainment'][t['name']])])

    def cost(row):
        """Read the mean known cost of distinct evaluated inventories.

        Parameters
        ----------
        row : dict
            One verified scientific evaluation or strategy-summary record.

        Returns
        -------
        float or None
            Mean implementation cost in USD when all evaluated inventory costs
            are known; otherwise None.
        """
        c = row.get('evaluated_implementation', {}).get('total_cost_usd', {})
        return c['known_cost_statistics']['mean'] if c.get('known') and not c.get('unknown') else None

    if 'tradeoff' in kinds:
        objectives = report.get('objectives', [])
        frontier = report.get('pareto_nondominated') or {}
        # Pareto membership is defined in the full objective space, not by these projections.
        for j, spec in enumerate(objectives):
            name, loc, q = (spec[k] for k in ('metric', 'location', 'quantity'))
            eligible = [r for r in rows if cost(r) is not None and 'objective_means' in r]
            if not selected(name, loc):
                continue
            if len(eligible) < 2:
                skip('tradeoff', 'At least two eligible strategies required', objective=spec)
                continue
            fig, ax = figure()
            for r in eligible:
                x, y = cost(r), r['objective_means'][j]
                ax.scatter(x, y, marker='o' if frontier.get(r['name']) else 'x')
                ax.annotate(r['name'], (x, y), xytext=(4, 4), textcoords='offset points')
            ax.margins(x=.15, y=.12)
            save(fig, ax, 'tradeoff', 'Strategy objectives (circle = full-space nondominated)',
                 'Mean implementation cost (USD)', label(name, loc, q, unit(eligible[0], name)), objective=spec)
        for t in report.get('targets', []):
            if not selected(t['metric'], t['location']):
                continue
            eligible = [r for r in rows if cost(r) is not None and t['name'] in r.get('decisions', {}).get('targets', {})]
            if len(eligible) < 2:
                skip('tradeoff', 'At least two eligible strategies required', target=t)
                continue
            fig, ax = figure()
            for r in eligible:
                x, y = cost(r), r['decisions']['targets'][t['name']]['fraction_lower']
                ax.scatter(x, y)
                ax.annotate(r['name'], (x, y), xytext=(4, 4), textcoords='offset points')
            ax.margins(x=.15)
            ax.set_ylim(-.03, 1.08)
            save(fig, ax, 'tradeoff', f'Strategy cost versus attainment: {t["name"]}',
                 'Mean implementation cost (USD)', 'Empirical attainment fraction', target=t)
    if 'effectiveness' in kinds:
        spec = report.get('cost_effectiveness')
        if spec and selected(spec['metric'], spec['location']):
            eligible = [(r, r.get('decisions', {}).get('cost_effectiveness', {}).get('cost_per_beneficial_unit')) for r in rows]
            eligible = [(r, s) for r, s in eligible if s is not None]
            if len(eligible) >= 2:
                fig, ax = figure()
                ax.bar([r['name'] for r, s in eligible], [s['mean'] for r, s in eligible])
                ax.tick_params(axis='x', labelrotation=20)
                save(fig, ax, 'effectiveness', 'Mean cost per beneficial unit (known costs, positive benefits only)',
                     'Strategy', f'USD / {unit(eligible[0][0], spec["metric"])}', definition=spec,
                     included_evaluations={r['name']: s['n'] for r,s in eligible})
            else:
                skip('effectiveness', 'At least two eligible strategies required', definition=spec)
    if source.read_bytes() != raw:
        raise ValueError('Decision report changed during plotting')
    write_json(out / 'plot_index.json', {'schema_version': 1, 'kind': 'bmp_decision_plots',
        'report_sha256': sha256(raw).hexdigest(), 'plots': index, 'skipped': skipped,
        'interpretation': 'Descriptive results, not confidence intervals. Missing plots indicate unavailable or unselected data.'})
    return out / 'plot_index.json'
