"""
Tests for Helm chart structure and required fields.
Validates Requirements 6.1, 6.2 by parsing YAML files directly.
"""
import os
import yaml
import pytest

HELM_DIR = os.path.join(os.path.dirname(__file__), "..", "helm", "deepfake-detection")
CHART_YAML = os.path.join(HELM_DIR, "Chart.yaml")
VALUES_YAML = os.path.join(HELM_DIR, "values.yaml")
DEPLOYMENT_YAML = os.path.join(HELM_DIR, "templates", "deployment.yaml")
HPA_YAML = os.path.join(HELM_DIR, "templates", "hpa.yaml")


def _load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _read_text(path):
    with open(path) as f:
        return f.read()


# ---------------------------------------------------------------------------
# Chart.yaml
# ---------------------------------------------------------------------------

def test_chart_yaml_has_required_fields():
    """Chart.yaml must have apiVersion, name, version, appVersion."""
    chart = _load_yaml(CHART_YAML)
    for field in ("apiVersion", "name", "version", "appVersion"):
        assert field in chart, f"Chart.yaml missing required field: {field}"


# ---------------------------------------------------------------------------
# values.yaml
# ---------------------------------------------------------------------------

def test_values_yaml_has_image_config():
    """values.yaml must have image.repository and image.tag."""
    values = _load_yaml(VALUES_YAML)
    assert "image" in values, "values.yaml missing 'image' key"
    assert "repository" in values["image"], "values.yaml missing 'image.repository'"
    assert "tag" in values["image"], "values.yaml missing 'image.tag'"


def test_values_yaml_has_replica_count():
    """values.yaml must have replicaCount."""
    values = _load_yaml(VALUES_YAML)
    assert "replicaCount" in values, "values.yaml missing 'replicaCount'"


def test_values_yaml_has_resources():
    """values.yaml must have resources.requests and resources.limits."""
    values = _load_yaml(VALUES_YAML)
    assert "resources" in values, "values.yaml missing 'resources'"
    assert "requests" in values["resources"], "values.yaml missing 'resources.requests'"
    assert "limits" in values["resources"], "values.yaml missing 'resources.limits'"


def test_values_yaml_has_hpa_config():
    """values.yaml must have hpa.minReplicas, hpa.maxReplicas, hpa.targetCPUUtilizationPercentage."""
    values = _load_yaml(VALUES_YAML)
    assert "hpa" in values, "values.yaml missing 'hpa'"
    hpa = values["hpa"]
    for key in ("minReplicas", "maxReplicas", "targetCPUUtilizationPercentage"):
        assert key in hpa, f"values.yaml missing 'hpa.{key}'"


# ---------------------------------------------------------------------------
# templates/deployment.yaml (raw text — contains Helm template directives)
# ---------------------------------------------------------------------------

def test_deployment_template_has_liveness_probe():
    """deployment.yaml template must contain livenessProbe."""
    text = _read_text(DEPLOYMENT_YAML)
    assert "livenessProbe" in text, "deployment.yaml missing livenessProbe"


def test_deployment_template_has_readiness_probe():
    """deployment.yaml template must contain readinessProbe."""
    text = _read_text(DEPLOYMENT_YAML)
    assert "readinessProbe" in text, "deployment.yaml missing readinessProbe"


def test_deployment_template_has_resource_limits():
    """deployment.yaml template must contain resources section."""
    text = _read_text(DEPLOYMENT_YAML)
    assert "resources:" in text, "deployment.yaml missing resources section"


# ---------------------------------------------------------------------------
# templates/hpa.yaml (raw text — contains Helm template directives)
# ---------------------------------------------------------------------------

def test_hpa_template_has_min_max_replicas():
    """hpa.yaml template must contain minReplicas and maxReplicas."""
    text = _read_text(HPA_YAML)
    assert "minReplicas" in text, "hpa.yaml missing minReplicas"
    assert "maxReplicas" in text, "hpa.yaml missing maxReplicas"


def test_hpa_template_has_cpu_metric():
    """hpa.yaml template must contain a cpu metric."""
    text = _read_text(HPA_YAML)
    assert "cpu" in text, "hpa.yaml missing cpu metric"


def test_hpa_template_has_stabilization_windows():
    """hpa.yaml template must contain stabilizationWindowSeconds."""
    text = _read_text(HPA_YAML)
    assert "stabilizationWindowSeconds" in text, "hpa.yaml missing stabilizationWindowSeconds"
