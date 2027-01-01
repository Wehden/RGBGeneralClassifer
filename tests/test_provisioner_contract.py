"""The privileged source Pod must never grant privileges to its CI syntax check."""
import importlib.util
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('provisioner_contract', ROOT / 'ci/provisioner_contract.py')
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def test_candidate_provisioner_is_only_parsed_without_host_access():
    manifest = yaml.safe_load((ROOT / 'deploy/storage-provision-home.yaml').read_text())
    command = contract.parse_command(manifest)
    assert '--privileged' not in command
    assert not any(flag in command for flag in ['--mount', '-v', '--pid=host', '--network=host'])
    assert '--network' in command and 'none' in command and '--cap-drop=ALL' in command
    assert command[-3:-1] == ['-n', '-c']
    assert command[-1] == manifest['spec']['containers'][0]['args'][0]
