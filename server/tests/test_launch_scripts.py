"""Exercise installation failure handling and saved settings without a GPU/downloads."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SERVER = Path(__file__).resolve().parents[1]


class LaunchScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.server = self.root / "server space's 中文"
        self.server.mkdir()
        for name in ('start.sh', 'install.sh'):
            shutil.copy2(SERVER / name, self.server / name)
        (self.server / 'sash').mkdir()
        (self.server / 'sash/server.py').touch()
        self.model = self.root / "model ' 中文 $(touch SHOULD_NOT_EXIST)"
        self.model.mkdir()
        (self.model / 'config.json').write_text('{}')
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        self.executable(self.bin / 'uname', '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n')
        for name in ('apt-get', 'dpkg', 'cc', 'git'):
            self.executable(self.bin / name, '#!/bin/sh\nexit 0\n')
        self.executable(self.bin / 'sudo', '#!/bin/sh\nexec "$@"\n')
        self.executable(self.bin / 'curl', '#!/bin/sh\necho "Unexpected network access" >&2\nexit 99\n')
        self.rocm = self.root / 'rocm space'
        (self.rocm / 'bin').mkdir(parents=True)
        (self.rocm / '.info').mkdir()
        (self.rocm / '.info/version').write_text('7.1.0-20\n')
        self.executable(self.rocm / 'bin/rocminfo', '#!/bin/sh\n'
                        '[ "${FAIL_GPU:-0}" = 0 ] || exit 1\n'
                        'echo "  Name:                    gfx1201"\n'
                        'echo "  Marketing Name:          AMD Radeon RX 9070 XT"\n')
        python = self.server / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        self.executable(python, f'#!{sys.executable}\n' + '''import json, os, sys
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'args': sys.argv[1:], 'model': os.getenv('MODEL_PATH'),
                        'rocm': os.getenv('ROCM_PATH'), 'cwd': os.getcwd(),
                        'storage': {key: os.getenv(key) for key in ('UV_PYTHON_INSTALL_DIR',
                            'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR', 'HF_HOME',
                            'TRITON_CACHE_DIR', 'MIOPEN_USER_DB_PATH')},
                        'stdin': sys.stdin.read() if sys.argv[1:] == ['-'] else None}) + '\\n')
if sys.argv[1:] == ['-'] and 'DOWNLOADED_MODEL' in os.environ:
    print(os.environ['DOWNLOADED_MODEL'])
if os.getenv('FAIL_PIP') and sys.argv[1:3] == ['-m', 'pip']:
    sys.exit(17)
if sys.argv[1:4] == ['-m', 'pip', 'show']:
    sys.exit(int(os.getenv('NVIDIA_TRITON_INSTALLED', '0')) ^ 1)
''')
        self.log = self.root / 'calls.jsonl'
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}',
                    'ROCM_PATH': str(self.rocm), 'CALL_LOG': str(self.log)}
        for key in ('MODEL_PATH', 'MODEL_REPO', 'PYTHON_BIN', 'VENV_DIR', 'APP_DIR',
                    'TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'MIOPEN_USER_DB_PATH',
                    'MIOPEN_CUSTOM_CACHE_DIR', 'XDG_CACHE_HOME', 'TORCH_INDEX_URL',
                    'TORCH_VERSION', 'PYTHON_VERSION'):
            self.env.pop(key, None)

    @staticmethod
    def executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_script(self, name, *args, **env):
        return subprocess.run(['bash', str(self.server / name), *args],
                              env={**self.env, **env}, cwd=self.root,
                              text=True, capture_output=True)

    def install(self, *args, **env):
        return self.run_script('install.sh', '--model-path', str(self.model), *args, **env)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_install_and_restart_preserve_literal_model_path(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.run_script('start.sh', '--port', '8001')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))
        self.assertEqual(self.calls()[-1]['rocm'], str(self.rocm))
        self.assertIn('8001', self.calls()[-1]['args'])
        self.assertFalse((self.root / 'SHOULD_NOT_EXIST').exists())

    def test_explicit_model_overrides_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'other model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_PATH=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_model_repo_download_is_not_masked_by_saved_path(self):
        self.assertEqual(self.install().returncode, 0)
        other = self.root / 'downloaded model'
        other.mkdir()
        (other / 'config.json').touch()
        result = self.run_script('start.sh', MODEL_REPO='owner/repo', DOWNLOADED_MODEL=str(other))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(other))

    def test_failed_dependency_install_does_not_replace_saved_settings(self):
        self.assertEqual(self.install().returncode, 0)
        settings = self.server / '.install-cache/launch.env'
        before = settings.read_bytes()
        result = self.install(FAIL_PIP='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Installation failed', result.stderr)
        self.assertEqual(settings.read_bytes(), before)
        self.assertNotIn('Server installation complete', result.stdout)

    def test_gpu_failure_stops_before_installing_packages(self):
        result = self.install(FAIL_GPU='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.log.exists())

    def test_missing_model_fails_before_installing_packages(self):
        result = self.run_script('install.sh', '--model-path', str(self.root / 'missing'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('No config.json', result.stderr)
        self.assertFalse(self.log.exists())

    def test_rocm_torch_index_follows_installed_rocm(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        torch_calls = [c['args'] for c in self.calls() if 'torchvision' in c['args']]
        self.assertTrue(torch_calls)
        self.assertIn('https://download.pytorch.org/whl/rocm7.1', torch_calls[0])

    def test_non_rdna4_gpu_is_rejected_before_installing_packages(self):
        self.executable(self.rocm / 'bin/rocminfo', '#!/bin/sh\necho "  Name: gfx1100"\n')
        result = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('gfx1100', result.stderr)
        self.assertFalse(self.log.exists())

    def test_nvidia_triton_wheel_is_replaced(self):
        result = self.install(NVIDIA_TRITON_INSTALLED='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        args = [' '.join(c['args']) for c in self.calls()]
        self.assertTrue(any('uninstall -y triton' in a for a in args))
        self.assertTrue(any('--force-reinstall --no-deps triton-rocm' in a for a in args))

    def test_install_does_not_start_server_and_repeat_reuses_settings(self):
        result = self.install(MODEL_PATH='/old/environment/model')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('install.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any(c['args'][:2] == ['-m', 'sash.server'] for c in self.calls()))
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls()[-1]['model'], str(self.model))

    def test_first_install_creates_python_environment_with_uv(self):
        template = self.root / 'python-template'
        shutil.copy2(self.server / '.venv/bin/python', template)
        shutil.rmtree(self.server / '.venv')
        self.executable(self.bin / 'uv', f'#!{sys.executable}\n' + '''import os, sys
from pathlib import Path
assert sys.argv[1:5] == ['venv', '--python', '3.12', '--seed'], sys.argv
target = Path(sys.argv[5]) / 'bin/python'
target.parent.mkdir(parents=True)
target.write_text(Path(os.environ['PYTHON_TEMPLATE']).read_text())
target.chmod(0o755)
''')
        result = self.install(PYTHON_TEMPLATE=str(template))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.server / '.install-cache/launch.env').is_file())

    def test_install_and_runtime_caches_follow_project_directory(self):
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        cache = self.server / '.install-cache'
        for key in ('UV_PYTHON_INSTALL_DIR', 'UV_CACHE_DIR', 'PIP_CACHE_DIR', 'TMPDIR',
                    'TRITON_CACHE_DIR'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)
        result = self.run_script('start.sh')
        self.assertEqual(result.returncode, 0, result.stderr)
        for key in ('TMPDIR', 'HF_HOME', 'TRITON_CACHE_DIR', 'MIOPEN_USER_DB_PATH'):
            self.assertTrue(Path(self.calls()[-1]['storage'][key]).is_relative_to(cache), key)


if __name__ == '__main__':
    unittest.main()
