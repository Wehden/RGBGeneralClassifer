"""Qualify deployment images with real Redis on an isolated, unpublished network."""
import argparse
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile

import yaml
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def deployment_redis_image(manifest=None):
    """Qualify the reviewed candidate manifest, never an unrelated test pin."""
    documents = yaml.safe_load_all((manifest or ROOT / 'deploy/app.yaml').read_text())
    images = [container['image'] for doc in documents
              if doc and doc.get('kind') == 'Deployment' and doc.get('metadata', {}).get('name') == 'rgb-redis'
              for container in doc['spec']['template']['spec']['containers']
              if container.get('name') == 'redis']
    if len(images) != 1 or not images[0].startswith('redis:') or '@sha256:' not in images[0]:
        raise ValueError('Expected one immutable Redis deployment image')
    return images[0]


def docker(*args, capture=False):
    result = subprocess.run(['docker', *map(str, args)], check=True, text=True,
                            stdout=subprocess.PIPE if capture else None)
    return result.stdout if capture else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service-image', default='rgb-classifier:ci')
    parser.add_argument('--board-image', default='rgb-board-yoloe:ci')
    args = parser.parse_args()
    redis_image = deployment_redis_image()
    print('Qualifying candidate Redis image:', redis_image, flush=True)
    prefix = 'rgb-ci-' + uuid4().hex[:12]
    network, volume = prefix + '-network', prefix + '-images'
    redis_name, service_name = prefix + '-redis', prefix + '-service'
    board_name = prefix + '-board'
    token, password = secrets.token_hex(32), secrets.token_hex(32)
    if os.environ.get('GITHUB_ACTIONS'):
        print('::add-mask::' + token, flush=True)
        print('::add-mask::' + password, flush=True)
    docker('pull', redis_image)
    try:
        docker('network', 'create', '--internal', network)
        docker('volume', 'create', volume)
        with tempfile.TemporaryDirectory(prefix='rgb-ci-') as directory:
            directory = Path(directory)
            config = directory / 'redis.conf'
            config.write_text('appendonly yes\nprotected-mode yes\nrequirepass ' + password + '\n')
            config.chmod(0o644)  # Only the private temporary parent and container can access it.
            env = directory / 'runtime.env'
            env.write_text(
                f'REDIS_URL=redis://:{password}@redis:6379/0\nINGEST_TOKEN={token}\n'
                'SOURCES_JSON={"synthetic-ci":{"location":"Synthetic CI bench"}}\n'
                'IMAGE_DIR=/data/images\nVLM_ENDPOINTS_JSON=[]\n'
                'ARCHIVE_URL=https://synthetic-ci.invalid\nOUTBOX_DB=/data/outbox.sqlite3\n'
                f'CI_EVENT_ID={uuid4()}\n')
            env.chmod(0o600)
            docker('run', '--rm', '--network', 'none', '--user', '0:0',
                   '--mount', f'type=volume,src={volume},dst=/data',
                   '--entrypoint', 'python', args.service_image, '-c',
                   "import os;os.chown('/data',1000,1000);os.chmod('/data',0o700)")
            docker('run', '-d', '--name', redis_name, '--network', network,
                   '--network-alias', 'redis', '--mount', f'type=bind,src={config},dst=/ci/redis.conf,readonly',
                   redis_image, 'redis-server', '/ci/redis.conf')
            docker('run', '-d', '--name', service_name, '--network', network,
                   '--network-alias', 'service', '--env-file', env,
                   '--mount', f'type=volume,src={volume},dst=/data', args.service_image)
            network_info = json.loads(docker('network', 'inspect', network, capture=True))[0]
            assert network_info['Internal']
            for name in [service_name, redis_name]:
                info = json.loads(docker('inspect', name, capture=True))[0]
                assert not info['HostConfig']['PortBindings'], 'Test ports must stay unpublished'
                if name == service_name:
                    assert info['Config']['User'] == '1000:1000'

            def phase(name):
                docker('run', '--rm', '--network', network, '--env-file', env,
                       '--env', 'PYTHONPATH=/app',
                       '--mount', f'type=bind,src={ROOT / "ci"},dst=/ci,readonly',
                       '--entrypoint', 'python', args.service_image, '/ci/container_contract.py', name)

            phase('initial')
            docker('stop', redis_name)
            phase('outage')
            docker('start', redis_name)
            docker('restart', service_name)
            phase('recovered')
            # The actual board dependencies, LiteRT/ONNX runtimes and model files.
            docker('run', '--rm', '--network', 'none',
                   '--env', 'PYTHONPATH=/app',
                   '--mount', f'type=bind,src={ROOT / "ci"},dst=/ci,readonly',
                   '--entrypoint', 'python', args.board_image, '/ci/board_contract.py')
            # Start the image's real CMD without a camera or external connectivity.
            docker('run', '-d', '--name', board_name, '--network', network,
                   '--network-alias', 'board', '--env-file', env,
                   '--tmpfs', '/data:rw,uid=1000,gid=1000,mode=0700', args.board_image)
            info = json.loads(docker('inspect', board_name, capture=True))[0]
            assert info['Config']['User'] == '1000:1000' and not info['HostConfig']['PortBindings']
            phase('board')
    finally:
        reports = ROOT / 'ci-results'
        reports.mkdir(exist_ok=True)
        with (reports / 'container-service.log').open('w') as log:
            subprocess.run(['docker', 'logs', service_name], stdout=log, stderr=subprocess.STDOUT)
        with (reports / 'container-board.log').open('w') as log:
            subprocess.run(['docker', 'logs', board_name], stdout=log, stderr=subprocess.STDOUT)
        for name in [board_name, service_name, redis_name]:
            subprocess.run(['docker', 'rm', '-f', '-v', name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        for kind, name in [('volume', volume), ('network', network)]:
            subprocess.run(['docker', kind, 'rm', name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)


if __name__ == '__main__':
    main()
