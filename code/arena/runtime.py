"""Portable Docker paths, optional Colima ownership, and source snapshots."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent


def add_runtime_arguments(parser):
    parser.add_argument('--sc2-path', default=os.environ.get('SC2PATH', str(ROOT.parent / 'assets/StarCraftII')),
                        help='Extracted Linux SC2 4.10 directory')
    parser.add_argument('--docker-context', help='Docker context; defaults to the current context')
    parser.add_argument('--image', default='sc2-arena:local')
    parser.add_argument('--colima-profile', help='Optionally start/restore this existing Colima profile')
    parser.add_argument('--keep-vm', action='store_true', help='Keep a Colima VM started by this command')
    parser.add_argument('--alignmutex', type=int, choices=(0, 1),
                        help='Mutex shim: default 1 only for Apple Silicon with managed Colima, else 0')


def docker_prefix(context=None):
    return ['docker'] + (['--context', context] if context else [])


def snapshot_sources(source, destination):
    hashes = {}
    for path in sorted(Path(source).glob('*.py')):
        data = path.read_bytes()
        (Path(destination) / path.name).write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    return hashes


def remove_owned_container(name, environment, context=None, run=subprocess.run):
    if not name.startswith('sc2-arena-'):
        raise ValueError('Refusing cleanup outside the arena container namespace')
    result = run(docker_prefix(context) + ['rm', '--force', name], env=environment,
                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=20)
    if result.returncode and 'No such container' not in result.stderr:
        raise RuntimeError(result.stderr.strip() or 'Owned container removal failed')


class Runtime:
    def __init__(self, args):
        self.game = Path(args.sc2_path).expanduser().resolve()
        self.profile = args.colima_profile
        expected_context = 'colima-' + self.profile if self.profile else None
        if self.profile and args.docker_context not in (None, expected_context):
            raise ValueError('--docker-context must match the managed --colima-profile')
        self.context = args.docker_context or expected_context
        self.image = args.image
        self.keep_vm = args.keep_vm
        self.alignmutex = bool(args.alignmutex) if args.alignmutex is not None else (
            sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64') and bool(self.profile))
        self.environment = os.environ.copy()
        self.initial_vm_status = None
        self.start_attempted = False
        self.vm_started = False
        self.vm_stopped = None

    @property
    def docker(self):
        return docker_prefix(self.context)

    def describe(self):
        return {'sc2_path': str(self.game), 'docker_context': self.context or 'current',
                'image': self.image, 'colima_profile': self.profile,
                'alignmutex': self.alignmutex}

    def validate(self):
        if not shutil.which('docker'):
            raise RuntimeError('Docker is not installed')
        if self.profile and not shutil.which('colima'):
            raise RuntimeError('Colima is required for --colima-profile')
        if not (self.game / 'Versions/Base75689/SC2_x64').is_file():
            raise RuntimeError('Linux SC2 4.10 executable not found under --sc2-path')
        if not (self.game / 'Maps/Melee/Flat64.SC2Map').is_file():
            raise RuntimeError('Maps/Melee/Flat64.SC2Map not found under --sc2-path')

    def start(self, output):
        if self.profile:
            inventory = subprocess.check_output(['colima', 'list', '--json'], text=True, timeout=20)
            profiles = [json.loads(line) for line in inventory.splitlines() if line.strip()]
            selected = next((v for v in profiles if v['name'] == self.profile), None)
            if selected is None:
                raise RuntimeError('Colima profile does not exist; create it before launch')
            self.initial_vm_status = selected['status']
            if self.initial_vm_status != 'Running':
                self.start_attempted = True
                with (Path(output) / 'vm.log').open('w') as stream:
                    subprocess.run(['colima', 'start', '--profile', self.profile, '--activate=false'],
                                   stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=120)
                self.vm_started = True
        return subprocess.check_output(self.docker + ['image', 'inspect', '--format', '{{.Id}}', self.image],
                                       env=self.environment, text=True, timeout=20).strip()

    def close(self, output):
        errors = []
        if self.start_attempted and not self.keep_vm:
            try:
                result = subprocess.run(['colima', 'stop', '--profile', self.profile],
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
                (Path(output) / 'vm-stop.log').write_text(result.stdout)
                self.vm_stopped = result.returncode == 0
                if not self.vm_stopped:
                    errors.append({'resource': 'colima_vm', 'error': 'Stop returned nonzero'})
            except Exception as exc:
                errors.append({'resource': 'colima_vm', 'error': str(exc)})
        return errors

    def native_command(self, name, source, runs, script, arguments=(), interactive=False):
        command = self.docker + ['run', '--rm', '--init', '--pull', 'never', '--platform', 'linux/amd64',
                                 '--name', name, '--shm-size=1g']
        if interactive:
            command.append('--interactive')
        command += ['--mount', f'type=bind,src={self.game},dst=/opt/sc2,readonly',
                    '--mount', f'type=bind,src={Path(source).resolve()},dst=/arena,readonly',
                    '--mount', f'type=bind,src={Path(runs).resolve()},dst=/runs',
                    '--env', 'SC2PATH=/opt/sc2', '--env', f'SC2_USE_ALIGNMUTEX={int(self.alignmutex)}',
                    self.image, 'python', script]
        return command + list(arguments)
