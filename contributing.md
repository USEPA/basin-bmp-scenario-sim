## Welcome!

We’re so glad you’re thinking about contributing to an EPA open source project! If you’re unsure about anything, just ask — or submit your issue or pull request anyway. The worst that can happen is we’ll politely ask you to change something. We appreciate all friendly contributions.

We encourage you to read this project’s CONTRIBUTING policy (you are here), its [LICENSE](license.md), and its [README](readme.md).

All contributions to this project will be released under the MIT dedication. By submitting a pull request or issue, you are agreeing to comply with this waiver of copyright interest.

If you have any questions or want to read more, check out [EPA's Open Source Software and Code Repositories page](https://www.epa.gov/developers/open-source-software-and-code-repositories).

## Framework and scientific model development

Read the [architecture guide](docs/development.md) before changing
internal responsibilities. From the repository root, run `python -m pip install -e .`
to install the framework and its test dependencies. Keep independent workflows
free of imports from the bundled models. Prefer explicit state ownership and ordinary
functions over unnecessary wrappers. Implement scientific evaluators against
the documented [evaluation contract](docs/model_integration.md).

Run the [verification checks](docs/development.md) and update the
relevant [guides](readme.md#framework-guides) with the same change. Document changes to units,
scientific assumptions, schemas, RNG policies and public contracts. Preserve
numerical goldens unless a scientific change explicitly justifies new values.
Keep development history in version control rather than in user documentation.

Document every Python module and named function in NumPy style, including
private helpers and tests. Run `python scripts/check_docstrings.py` before
submitting a change; see the [documentation checks](docs/development.md#contributor-checks)
for the convention and its verification limits.
