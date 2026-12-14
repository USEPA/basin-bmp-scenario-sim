"""Protect experiment identities, caller-owned lifetimes and artifact bytes."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO, TextIOWrapper
import json

import numpy as np
import pytest

from basin_bmp_sim.common import json_io
from basin_bmp_sim.common.random_streams import evaluation_seed, experiment_evaluation_seed
from basin_bmp_sim.config.evaluation import parse_evaluation
from basin_bmp_sim.execution.evaluation import evaluate_inventory, open_evaluator
from basin_bmp_sim.execution.experiments import iter_evaluation_replicates


METRICS = [{"name": "export", "unit": "kg/yr", "spatial_support": "study_area",
            "location_ids": ["basin"], "temporal_support": "annual",
            "paired_baseline": True}]


def _configuration(*, parameter_sets=1, replicates=1, explicit=True, attributed=False):
    """Declare a small experiment with an optional explicit replicate design.

    Parameters
    ----------
    parameter_sets : int, optional
        Number of outer parameter settings; multiple settings use a named draw.
    replicates : int, optional
        Number of scientific repeats per inventory and outer setting.
    explicit : bool, optional
        Whether to include the experiment block rather than the ordinary seed policy.
    attributed : bool, optional
        Whether the evaluation requests reconciled per-placement impacts.

    Returns
    -------
    dict
        Evaluation configuration with paired annual outlet metrics and fixed seed.
    """
    config = {"schema_version": 1, "evaluation_base_seed": 173,
              "factory": "reference_backend.inventory_demo:create_evaluator",
              "metrics": deepcopy(METRICS)}
    if explicit:
        config["experiment"] = {"parameter_sets": parameter_sets, "replicates": replicates}
        if parameter_sets > 1:
            config["experiment"]["parameter_draws"] = {
                "gain": {"classification": "epistemic", "distribution": "uniform",
                         "low": 0, "high": 1},
            }
    if attributed:
        config["trajectory"] = {"sample_size": 3}
    return config


def _inventory():
    """Build a costed physical inventory with one full-parcel treatment.

    Returns
    -------
    dict
        Valid version-1 inventory with a two-hectare treatment costing 12 USD.
    """
    return {"schema_version": 1, "kind": "bmp_inventory", "realization_id": 7,
            "seed": 101, "stop_reason": "placement_limit", "bmp_count": 1,
            "total_cost_usd": 12.0,
            "placements": [{"placement_id": 1, "pid": "field-A", "cps": 340,
                            "cost_usd": 12.0,
                            "design": {"family": "infield", "metadata": {},
                                       "cost_quantity_ha": 2.0,
                                       "treated": [{"pid": "field-A", "fraction": 1.0}]}}]}


class _PreparedEvaluator:
    """Record preparation lifetime while producing a seed-dependent response."""

    metric_specs = METRICS

    def __init__(self, *, fail_at=None, events=None, parameter_set_id=1):
        """Initialize counters and an optional observable failure.

        Parameters
        ----------
        fail_at : int or None, optional
            Call number that raises, or None for successful evaluations.
        events : list or None, optional
            Caller-owned log of evaluation and cleanup events.
        parameter_set_id : int, optional
            Outer setting recorded in the event log.
        """
        self.fail_at = fail_at
        self.events = events
        self.parameter_set_id = parameter_set_id
        self.calls = 0
        self.closed = 0
        self.attributed_calls = 0

    def __call__(self, inventory, rng):
        """Return paired loads and mutate only the isolated evaluator inventory.

        Parameters
        ----------
        inventory : dict
            Gateway-owned copy of the fixed physical inventory.
        rng : numpy.random.Generator
            Seeded scientific generator for this evaluation cell.

        Returns
        -------
        dict
            Baseline 10 kg/yr and a stochastic scenario with a positive change.
        """
        self.calls += 1
        if self.events is not None:
            self.events.append(("evaluate", self.parameter_set_id, inventory["realization_id"]))
        inventory["seed"] = 0
        if self.calls == self.fail_at:
            raise RuntimeError("scientific call failed")
        return {"export": {"basin": {"baseline": 10.0, "scenario": 10.0 + float(rng.random())}}}

    def evaluate_with_impacts(self, inventory, rng):
        """Attribute the complete paired change to the inventory's single placement.

        Parameters
        ----------
        inventory : dict
            Gateway-owned inventory copy containing one BMP placement.
        rng : numpy.random.Generator
            Seeded scientific generator for the paired response.

        Returns
        -------
        tuple of dict and list
            Declared paired values and one reconciled signed impact record.
        """
        self.attributed_calls += 1
        values = self(inventory, rng)
        paired = values["export"]["basin"]
        return values, [{"placement_id": 1, "changes": {
            "export": {"basin": paired["scenario"] - paired["baseline"]},
        }}]

    def close(self):
        """Record cleanup so tests can verify that the caller owns the lifetime."""
        self.closed += 1
        if self.events is not None:
            self.events.append(("close", self.parameter_set_id))


def test_implicit_and_explicit_single_cell_keep_distinct_seed_identities():
    """Preserve ordinary seed policy and the explicit one-by-one experiment identity."""
    inventory = _inventory()
    digest = sha256(json_io.artifact_json_bytes(inventory)).hexdigest()
    implicit_plan = parse_evaluation(_configuration(explicit=False))
    explicit_plan = parse_evaluation(_configuration())
    implicit, = iter_evaluation_replicates(
        implicit_plan, inventory, _PreparedEvaluator(), parameter_set_id=1,
        inventory_sha256=digest,
    )
    explicit, = iter_evaluation_replicates(
        explicit_plan, inventory, _PreparedEvaluator(), parameter_set_id=1,
        inventory_sha256=digest,
    )
    assert implicit["evaluation_seed"] == evaluation_seed(173, 7)
    assert explicit["evaluation_seed"] == experiment_evaluation_seed(173, 1, 7, 1)
    assert implicit["evaluation_seed"] != explicit["evaluation_seed"]
    assert "parameter_set_id" not in implicit and "replicate_id" not in implicit
    assert (explicit["parameter_set_id"], explicit["replicate_id"]) == (1, 1)
    for row in (implicit, explicit):
        expected = 10.0 + float(np.random.default_rng(row["evaluation_seed"]).random())
        assert row["values"]["export"]["basin"]["scenario"] == expected


@pytest.mark.parametrize("attributed", [False, True])
def test_replicates_match_gateway_results_and_retain_original_inventory_bytes(attributed):
    """Match prior result bytes while preserving a noncanonical source-artifact digest.

    Parameters
    ----------
    attributed : bool
        Whether optional per-placement response attribution is requested.
    """
    plan = parse_evaluation(_configuration(parameter_sets=2, replicates=3, attributed=attributed))
    inventory = _inventory()
    original = deepcopy(inventory)
    raw = (json.dumps(inventory, separators=(",", ":")) + "\n\n").encode("utf-8")
    digest = sha256(raw).hexdigest()
    assert digest != sha256(json_io.artifact_json_bytes(inventory)).hexdigest()
    evaluator = _PreparedEvaluator()
    actual = list(iter_evaluation_replicates(
        plan, inventory, evaluator, parameter_set_id=2, inventory_sha256=digest,
    ))
    expected = []
    for replicate_id in (1, 2, 3):
        row = evaluate_inventory(
            inventory, _PreparedEvaluator(), plan.metrics, plan.base_seed,
            seed_override=experiment_evaluation_seed(173, 2, 7, replicate_id),
            attributed_impacts=attributed,
        )
        row.update(parameter_set_id=2, replicate_id=replicate_id, inventory_sha256=digest)
        expected.append(row)
    assert [json_io.artifact_json_bytes(row) for row in actual] == [
        json_io.artifact_json_bytes(row) for row in expected
    ]
    assert [row["replicate_id"] for row in actual] == [1, 2, 3]
    assert evaluator.attributed_calls == (3 if attributed else 0)
    assert inventory == original


@pytest.mark.parametrize("outcome", ["complete", "stop", "fail"])
def test_replicate_iterator_leaves_cleanup_to_its_caller(outcome):
    """Keep evaluator cleanup outside success, early iterator close and evaluation failure.

    Parameters
    ----------
    outcome : str
        Whether to exhaust the iterator, stop after one row, or fail on call two.
    """
    plan = parse_evaluation(_configuration(replicates=3))
    evaluator = _PreparedEvaluator(fail_at=2 if outcome == "fail" else None)
    with open_evaluator(lambda parameters, inputs: evaluator, {}, {}, plan.metrics) as prepared:
        rows = iter_evaluation_replicates(
            plan, _inventory(), prepared, parameter_set_id=1, inventory_sha256="a" * 64,
        )
        if outcome == "stop":
            assert next(rows)["replicate_id"] == 1
            rows.close()
            assert evaluator.calls == 1
        elif outcome == "fail":
            with pytest.raises(RuntimeError, match="scientific call failed"):
                list(rows)
            assert evaluator.calls == 2
        else:
            assert len(list(rows)) == evaluator.calls == 3
        assert evaluator.closed == 0
    assert evaluator.closed == 1


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_artifact_encoder_matches_original_text_writer(tmp_path, monkeypatch, newline):
    """Retain original artifact bytes and hashes under LF and Windows CRLF translation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for an exclusively created JSON artifact.
    monkeypatch : pytest.MonkeyPatch
        Temporarily selects the encoder's native newline convention.
    newline : str
        Output newline used by the historical text writer and the shared encoder.
    """
    payload = {"name": "\u00e9\nfield\r\n", "nested": {"ids": [9007199254740993, None]},
               "value": 0.25}
    with BytesIO() as raw:
        with TextIOWrapper(raw, encoding="utf-8", newline=newline) as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            expected = raw.getvalue()
    monkeypatch.setattr(json_io.os, "linesep", newline)
    actual = json_io.artifact_json_bytes(payload)
    destination = tmp_path / "inventory.json"
    json_io.write_json(destination, payload)
    assert actual == expected == destination.read_bytes()
    assert sha256(actual).hexdigest() == sha256(destination.read_bytes()).hexdigest()
    assert actual.endswith(newline.encode("ascii"))
    assert b"\\u00e9" in actual


@pytest.mark.parametrize("nonfinite", [float("nan"), float("inf"), -float("inf")])
def test_artifact_encoder_and_writer_reject_nonfinite_values(tmp_path, nonfinite):
    """Reject nonfinite artifacts instead of hashing an encoding the writer cannot produce.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory for the writer's reserved incomplete artifact.
    nonfinite : float
        NaN or signed infinity that strict JSON artifacts must reject.
    """
    with pytest.raises(ValueError):
        json_io.artifact_json_bytes({"value": nonfinite})
    with pytest.raises(ValueError):
        json_io.write_json(tmp_path / "invalid.json", {"value": nonfinite})
