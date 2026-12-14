"""Small evaluator fixture that reads every declared scientific asset."""
from reference_backend.inventory_demo import create_evaluator as _create_demo


def create_evaluator(parameters, input_files):
    # The numerical demo is independent of file contents; these tests exercise
    # the runner's provenance contract when its evaluator reads declared assets.
    """Prepare the evaluator fixture with its scientific or failure options.

    Parameters
    ----------
    parameters : dict
        Scientific parameter values and fault-injection options for the evaluator
        fixture.
    input_files : dict
        Named scientific asset paths supplied through the evaluator contract.

    Returns
    -------
    object
        Result of the fixture call to ``_create_demo``.
    """
    for path in input_files.values():
        path.read_bytes()
    return _create_demo(parameters, {})
