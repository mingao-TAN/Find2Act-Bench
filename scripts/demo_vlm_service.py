"""Own the demo's temporary Ollama service and release it before VLA loading."""
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import time
import urllib.request


class DemoVLMService:
    def __init__(self, output, model='qwen3-vl:8b-instruct'):
        self.output = Path(output)
        self.model = model
        self.process = None
        self.log = None

    def start(self):
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(('127.0.0.1', 11435)) == 0:
                raise RuntimeError('Port 11435 is occupied; existing service left untouched')
        model_root = Path(os.environ.get('B1K_OLLAMA_MODELS',Path.home()/'.ollama/models')).expanduser()
        family, tag = self.model.split(':', 1)
        if family != 'qwen3-vl' or tag not in ('8b-instruct', '32b-instruct'):
            raise ValueError(f'Unsupported local demo VLM: {self.model}')
        manifest = json.loads((model_root / f'manifests/registry.ollama.ai/library/{family}/{tag}').read_text())
        for layer in manifest['layers']:
            if not (model_root / 'blobs' / layer['digest'].replace(':', '-')).is_file():
                raise RuntimeError(f'The existing {self.model} model is incomplete')
        env = os.environ.copy()
        env.pop('LD_LIBRARY_PATH', None)
        env.update(OLLAMA_HOST='127.0.0.1:11435', OLLAMA_MODELS=str(model_root),
                   OLLAMA_CONTEXT_LENGTH='4096', OLLAMA_NUM_PARALLEL='1',
                   OLLAMA_MAX_LOADED_MODELS='1', OLLAMA_KEEP_ALIVE='-1',
                   OLLAMA_GPU_OVERHEAD='2147483648')
        self.log = (self.output / 'vlm-server.log').open('w')
        executable=os.environ.get('B1K_OLLAMA_BIN') or shutil.which('ollama') or '/usr/local/bin/ollama'
        self.process = subprocess.Popen([executable, 'serve'], env=env,
            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            for _ in range(30):
                if self.process.poll() is not None:
                    raise RuntimeError('Demo VLM service exited; inspect vlm-server.log')
                try:
                    with urllib.request.urlopen('http://127.0.0.1:11435/api/version', timeout=1) as response:
                        version = json.load(response)
                    (self.output / 'vlm-service.json').write_text(json.dumps(dict(
                        pid=self.process.pid, version=version, model=self.model,
                        managed_by_this_demo=True), indent=2) + '\n')
                    return
                except OSError:
                    time.sleep(1)
            raise TimeoutError('Demo VLM service startup timeout')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        if self.log is not None:
            self.log.close()
        if self.process is not None:
            (self.output / 'vlm-service-stopped.json').write_text(json.dumps(dict(
                pid=self.process.pid, returncode=self.process.returncode,
                stopped_only_own_service=True)) + '\n')
