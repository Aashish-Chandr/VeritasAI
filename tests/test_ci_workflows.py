"""Unit tests for CI workflow correctness.

Validates .github/workflows/ci.yml, .github/workflows/build-push.yml,
and Dockerfile structure against requirements 5.1, 5.2, 5.3, 5.4.
"""

import pathlib
import yaml
import pytest


CI_WORKFLOW = pathlib.Path(".github/workflows/ci.yml")
BUILD_PUSH_WORKFLOW = pathlib.Path(".github/workflows/build-push.yml")
DOCKERFILE = pathlib.Path("Dockerfile")


def _load_workflow(path: pathlib.Path) -> dict:
    """Load a GitHub Actions workflow YAML.

    PyYAML parses the bare ``on:`` key as the Python boolean ``True``.
    This helper normalises the result so callers can always use the
    string key ``"on"``.
    """
    data = yaml.safe_load(path.read_text())
    # Normalise True -> "on" (YAML 1.1 quirk)
    if True in data and "on" not in data:
        data["on"] = data.pop(True)
    return data


@pytest.fixture(scope="module")
def ci_workflow():
    return _load_workflow(CI_WORKFLOW)


@pytest.fixture(scope="module")
def build_push_workflow():
    return _load_workflow(BUILD_PUSH_WORKFLOW)


@pytest.fixture(scope="module")
def dockerfile_text():
    return DOCKERFILE.read_text()


# --- ci.yml tests ---

def test_ci_triggers_on_pull_request_to_main(ci_workflow):
    """Assert the CI workflow triggers on pull_request to main."""
    on = ci_workflow.get("on", {})
    pr = on.get("pull_request", {})
    branches = pr.get("branches", [])
    assert "main" in branches


def test_ci_has_test_job(ci_workflow):
    """Assert there is a job named 'test'."""
    assert "test" in ci_workflow.get("jobs", {})


def test_ci_has_security_scan_job(ci_workflow):
    """Assert there is a job named 'security-scan'."""
    assert "security-scan" in ci_workflow.get("jobs", {})


def test_ci_security_scan_needs_test(ci_workflow):
    """Assert security-scan job has needs: test."""
    security_scan = ci_workflow["jobs"]["security-scan"]
    needs = security_scan.get("needs", [])
    # needs can be a string or a list
    if isinstance(needs, str):
        needs = [needs]
    assert "test" in needs


def test_ci_test_job_runs_pytest(ci_workflow):
    """Assert the test job has a step that runs pytest."""
    steps = ci_workflow["jobs"]["test"].get("steps", [])
    run_commands = " ".join(step.get("run", "") for step in steps)
    assert "pytest" in run_commands


# --- build-push.yml tests ---

def test_build_push_triggers_on_push_to_main(build_push_workflow):
    """Assert build-push workflow triggers on push to main."""
    on = build_push_workflow.get("on", {})
    push = on.get("push", {})
    branches = push.get("branches", [])
    assert "main" in branches


def test_build_push_has_build_job(build_push_workflow):
    """Assert there is a job named 'build'."""
    assert "build" in build_push_workflow.get("jobs", {})


def test_build_push_has_push_job(build_push_workflow):
    """Assert there is a job named 'push'."""
    assert "push" in build_push_workflow.get("jobs", {})


def test_build_push_push_needs_build(build_push_workflow):
    """Assert push job has needs: build."""
    push_job = build_push_workflow["jobs"]["push"]
    needs = push_job.get("needs", [])
    if isinstance(needs, str):
        needs = [needs]
    assert "build" in needs


# --- Dockerfile tests ---

def test_dockerfile_has_builder_stage(dockerfile_text):
    """Assert Dockerfile contains 'AS builder' multi-stage build."""
    assert "AS builder" in dockerfile_text


def test_dockerfile_has_production_stage(dockerfile_text):
    """Assert Dockerfile contains 'AS production' multi-stage build."""
    assert "AS production" in dockerfile_text


def test_dockerfile_has_non_root_user(dockerfile_text):
    """Assert Dockerfile creates a non-root user."""
    assert "useradd" in dockerfile_text or "adduser" in dockerfile_text
