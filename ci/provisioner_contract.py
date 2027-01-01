"""Parse the candidate provisioner's script in its own image; never execute it."""
import json
from pathlib import Path
import subprocess
import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_command(manifest):
    assert manifest['kind'] == 'Pod'
    containers = manifest['spec']['containers']
    assert len(containers) == 1
    container = containers[0]
    assert container['command'] == ['sh', '-ec']
    assert len(container['args']) == 1
    image = container['image']
    assert image.startswith('alpine:')
    # Fixed flags: source YAML cannot add mounts, host namespaces or capabilities.
    return ['docker', 'run', '--rm', '--network', 'none', '--read-only',
            '--cap-drop=ALL', '--security-opt=no-new-privileges', '--user=65534:65534',
            '--entrypoint=/bin/sh', image, '-n', '-c', container['args'][0]]


def main():
    document = yaml.safe_load((ROOT / 'deploy/storage-provision-home.yaml').read_text())
    command = parse_command(document)
    image = document['spec']['containers'][0]['image']
    subprocess.run(['docker', 'pull', image], check=True)
    metadata = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image], text=True))[0]
    print('Candidate provisioner:', image, 'image ID:', metadata['Id'],
          'registry digests:', metadata.get('RepoDigests'), flush=True)
    subprocess.run(command, check=True)
    print('PASS provisioner shell syntax only; nsenter/exportfs/host writes NOT executed')


if __name__ == '__main__':
    main()
