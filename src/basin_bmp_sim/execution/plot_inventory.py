"""Render model-independent decision-report graphics without rerunning science."""
from __future__ import annotations

import argparse
import sys

from basin_bmp_sim.analysis.reporting.inventory_figures import KINDS, plot_report


def main(argv=None):
    """Render selected figure types from a completed inventory analysis report.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; invalid inputs or plotting errors terminate through
        argparse.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report')
    parser.add_argument('output_dir')
    parser.add_argument('--kind', action='append', choices=KINDS, help='Repeat to select plot types')
    parser.add_argument('--metric')
    parser.add_argument('--location')
    args = parser.parse_args(argv)
    try:
        print(plot_report(args.report, args.output_dir, kinds=args.kind, metric=args.metric, location=args.location))
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
