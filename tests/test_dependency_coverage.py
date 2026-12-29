"""Prevent dependency manifests and documented API acceptance from losing CI owners."""
import ast
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dependabot_covers_all_requirements_and_docker_manifest_directories():
    config = yaml.safe_load((ROOT / '.github/dependabot.yml').read_text())
    covered = {}
    for entry in config['updates']:
        covered.setdefault(entry['package-ecosystem'], set()).update(
            entry.get('directories', [entry.get('directory')]))
    for path in ROOT.rglob('requirements*.txt'):
        if '.git' in path.parts:
            continue
        parent = '/' + str(path.parent.relative_to(ROOT)).replace('.', '').strip('/')
        assert parent in covered['pip'], path
    for path in ROOT.rglob('Dockerfile*'):
        parent = '/' + str(path.parent.relative_to(ROOT)).replace('.', '').strip('/')
        assert parent in covered['docker'], path
    assert '/deploy' in covered['docker']  # Redis Deployment and provisioner Pod images.
    assert '/' in covered['github-actions'] and '/' in covered['npm']


def test_api_traceability_selectors_and_required_ci_lanes_exist():
    mapping = json.loads((ROOT / 'ci/api-contracts.json').read_text())
    # BaseLoader keeps the YAML `on` key a string rather than YAML 1.1 boolean.
    workflow = yaml.load((ROOT / '.github/workflows/ci.yml').read_text(), Loader=yaml.BaseLoader)
    assert {'pull_request', 'push'} <= set(workflow['on'])
    assert 'main' in workflow['on']['push']['branches']
    assert 'pull_request_target' not in workflow['on']
    assert set(workflow['jobs']['test']['needs']) == set(workflow['jobs']) - {'test'}
    assert mapping['job'] in workflow['jobs']
    spec = (ROOT / mapping['spec']).read_text()
    for requirement in mapping['requirements']:
        assert '| ' + requirement + ' |' in spec
    assert (ROOT / mapping['protected_archive_spec']).is_file()
    selectors = mapping['protected_archive_tests'] + [
        selector for group in mapping['requirements'].values() for selector in group]
    for selector in selectors:
        filename, name = selector.split('::')
        functions = {node.name for node in ast.parse((ROOT / filename).read_text()).body
                     if isinstance(node, ast.FunctionDef)}
        assert name in functions, selector
