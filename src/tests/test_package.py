import ast
import re
import subprocess
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path
import pytest

import meta_learn_lib as ml

SOURCE = Path(__file__).parent.parent
README = SOURCE.parent / "README.md"
HEAVY = ("clearml", "grain", "hydra", "matplotlib", "torch", "umap")


def test_the_examples_in_the_readme_run_and_the_first_one_ends_as_it_says():
    tuning, maml, recurrent = re.findall(r"```python\n(.*?)```", README.read_text(), flags=re.DOTALL)
    names = {}
    exec(tuning, names)
    assert abs(names["state"].hyperparameters["learning_rate"] - 0.09) < 0.01
    assert names["logs"]["validation_loss"] < 1e-9
    exec(maml, names)
    exec(recurrent, names)


TRAINING_NAMES = [name for name, value in vars(ml).items() if ".training." in str(getattr(value, "__module__", ""))]


@pytest.mark.parametrize("name", TRAINING_NAMES)
def test_every_public_name_of_the_training_part_has_a_help_text(name: str):
    help_text = getattr(ml, name).__doc__
    assert help_text is not None
    assert not help_text.startswith(f"{name}(")


def test_importing_the_library_loads_nothing_heavy():
    program = f"import sys, meta_learn_lib; print([name for name in {HEAVY} if name in sys.modules])"
    printed = subprocess.run([sys.executable, "-c", program], cwd=SOURCE, capture_output=True)
    assert printed.stdout.decode().strip() == "[]"


def test_the_examples_in_the_page_on_terms_run_and_end_as_they_should():
    page = (README.parent / "docs" / "terms.md").read_text()
    names = {}
    exec("\n".join(re.findall(r"```python\n(.*?)```", page, flags=re.DOTALL)), names)
    assert names["learned_rate"] > 0.05
    assert names["logs"]["val_loss"][-1] < 1e-6
    assert names["outputs"].shape == (8, 16)
    assert (names["output"] == 2.0).all()


def test_the_page_on_terms_only_names_what_is_there():
    page = (README.parent / "docs" / "terms.md").read_text()
    _, after = page.split("## What is there")
    table, _ = after.split("## Where this comes from")
    assert set(re.findall(r"`(\w+)`", table)) <= set(ml.terms.__all__)


@pytest.mark.parametrize(
    ("module", "missing"),
    [("runner.run", "grain"), ("data.streams", "torch"), ("logs.logs", "h5py"), ("reports.reports", "umap")],
)
def test_a_missing_heavy_package_is_named_with_the_way_to_get_it(module: str, missing: str):
    program = f"import sys; sys.modules[{missing!r}] = None; import meta_learn_lib.{module}"
    ended = subprocess.run([sys.executable, "-c", program], cwd=SOURCE, capture_output=True)
    said = ended.stderr.decode().splitlines()[-1]
    assert ended.returncode != 0
    assert f"not installed: {missing}." in said
    assert 'pip install "meta_learn_lib[runner]"' in said


def imported_by(folder: str) -> set[str]:
    def top_names(statement: ast.AST) -> set[str]:
        match statement:
            case ast.Import(names=names):
                return {name.name.split(".")[0] for name in names}
            case ast.ImportFrom(module=str(module), level=0):
                return {module.split(".")[0]}
            case _:
                return set()

    files = (SOURCE / "meta_learn_lib" / folder).glob("**/*.py")
    statements = [statement for file in files for statement in ast.walk(ast.parse(file.read_text()))]
    found = set().union(*(top_names(statement) for statement in statements))
    return found - set(sys.stdlib_module_names) - {"meta_learn_lib"}


def installed_with(requirements: list[str]) -> set[str]:
    wanted = {re.split(r"[\[>=<]", requirement)[0].lower() for requirement in requirements}
    return {
        package
        for package, distributions in packages_distributions().items()
        if wanted & {distribution.lower() for distribution in distributions}
    }


PROJECT = tomllib.loads((SOURCE.parent / "pyproject.toml").read_text())["project"]
CORE_PACKAGES = installed_with(PROJECT["dependencies"])
RUNNER_PACKAGES = installed_with(PROJECT["optional-dependencies"]["runner"])


@pytest.mark.parametrize("folder", ["runner", "data", "logs", "reports"])
def test_a_heavy_folder_lists_exactly_the_packages_it_imports(folder: str):
    heavy = imported_by(folder) - CORE_PACKAGES
    door = (SOURCE / "meta_learn_lib" / folder / "__init__.py").read_text()
    assert heavy == set(re.findall(r'"(\w+)"', door))
    assert heavy <= RUNNER_PACKAGES


@pytest.mark.parametrize(
    "folder",
    ["backend", "category", "choices", "environment", "language", "library", "training", "utility"],
)
def test_the_core_imports_only_what_every_install_brings(folder: str):
    assert imported_by(folder) <= CORE_PACKAGES
