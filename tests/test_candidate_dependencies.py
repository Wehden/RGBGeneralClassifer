"""Candidate image selection and required exporter qualification cannot drift."""
import importlib.util
from pathlib import Path
import pytest
import yaml
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('container_smoke', ROOT / 'scripts/ci-container-smoke.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_redis_smoke_selects_candidate_manifest_not_a_hardcoded_version(tmp_path):
    source = (ROOT / 'deploy/app.yaml').read_text()
    image = smoke.deployment_redis_image()
    replacement = 'redis:99.0-alpine@sha256:' + 'f' * 64
    path = tmp_path / 'candidate.yaml'
    path.write_text(source.replace(image, replacement))
    assert smoke.deployment_redis_image(path) == replacement
    path.write_text(source.replace(image, 'redis:latest'))
    with pytest.raises(ValueError):smoke.deployment_redis_image(path)


def test_actual_export_environment_is_a_required_ci_lane():
    workflow = yaml.load((ROOT / '.github/workflows/ci.yml').read_text(), Loader=yaml.BaseLoader)
    assert 'model-export' in workflow['jobs']['test']['needs']
    steps = workflow['jobs']['model-export']['steps']
    commands = '\n'.join(step.get('run', '') for step in steps)
    assert '-r requirements-model-export.txt' in commands
    assert 'pip check' in commands and 'ci/model_export_contract.py' in commands
