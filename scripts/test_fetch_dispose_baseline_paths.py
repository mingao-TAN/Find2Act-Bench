"""Path overrides for the private baseline; all services/interpreters are faked."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from demo_vlm_service import DemoVLMService
from fetch_dispose_ukgnav_pi05 import navigation_runtime


class BaselinePathTests(unittest.TestCase):
    def test_navigation_environment_overrides_and_config_precedence(self):
        with patch.dict(os.environ,{'B1K_UKGNAV_SOURCE':'/example/source',
                'B1K_UKGNAV_PYTHON':'/example/cpu/bin/python','B1K_UKGNAV_LIBRARY_PATH':'/example/native-lib'}):
            python,source,library=navigation_runtime({})
            self.assertEqual(str(python),'/example/cpu/bin/python');self.assertEqual(str(source),'/example/source')
            self.assertEqual(library,'/example/native-lib')
            python,source,library=navigation_runtime(dict(ukgnav_source='/config/source',
                ukgnav_python='/config/cpu/bin/python',ukgnav_library_path='/config/lib'))
            self.assertEqual(str(source),'/config/source');self.assertEqual(str(python),'/config/cpu/bin/python')
            self.assertEqual(library,'/config/lib')

    def test_ollama_uses_requested_binary_and_model_store(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);models=root/'models';output=root/'output';output.mkdir()
            manifest=models/'manifests/registry.ollama.ai/library/qwen3-vl/8b-instruct'
            manifest.parent.mkdir(parents=True);manifest.write_text(json.dumps({'layers':[{'digest':'sha256:example'}]}))
            (models/'blobs').mkdir();(models/'blobs/sha256-example').write_bytes(b'fake test fixture')
            child=MagicMock();child.pid=123;child.poll.return_value=None
            with patch.dict(os.environ,{'B1K_OLLAMA_MODELS':str(models),'B1K_OLLAMA_BIN':'/example/ollama'}), \
                 patch('demo_vlm_service.socket.socket') as socket, \
                 patch('demo_vlm_service.subprocess.Popen',return_value=child) as popen, \
                 patch('demo_vlm_service.urllib.request.urlopen',return_value=io.BytesIO(b'{"version":"test"}')):
                socket.return_value.__enter__.return_value.connect_ex.return_value=1
                service=DemoVLMService(output);service.start();service.log.close()
            self.assertEqual(popen.call_args.args[0],['/example/ollama','serve'])
            self.assertEqual(popen.call_args.kwargs['env']['OLLAMA_MODELS'],str(models))
            self.assertEqual(popen.call_args.kwargs['env']['OLLAMA_HOST'],'127.0.0.1:11435')

    def test_serving_shell_passes_external_paths_without_starting_model(self):
        with tempfile.TemporaryDirectory(prefix='b1k paths ') as directory:
            base=Path(directory);source=base/'openpi source';source.mkdir()
            interpreter=base/'fake python';interpreter.write_text(
                '#!/usr/bin/env python3\nimport json,os,sys\nprint(json.dumps(dict(args=sys.argv[1:],cache=os.environ["OPENPI_DATA_HOME"],stage=os.environ["B1K_STAGE_AUX"])))\n')
            interpreter.chmod(0o755)
            environment=base/'serve.env';environment.write_text('export B1K_STAGE_AUX=1\n')
            table=base/'gripper table.json';checkpoint=base/'adapted checkpoint';cache=base/'openpi cache'
            env=os.environ.copy();env.update(B1K_PI05_SOURCE=str(source),B1K_PI05_PYTHON=str(interpreter),
                B1K_PI05_SERVE_ENV=str(environment),B1K_PI05_GRIPPER_TABLE=str(table),
                B1K_PI05_CHECKPOINT=str(checkpoint),OPENPI_DATA_HOME=str(cache))
            script=Path(__file__).resolve().parent/'serve_policy.sh'
            result=subprocess.run(['bash',str(script)],env=env,text=True,capture_output=True,check=True)
            payload=json.loads(result.stdout)
            self.assertEqual(payload['args'][0],'scripts/b1k/serve_b1k.py')
            self.assertEqual(payload['args'][payload['args'].index('--gripper_table')+1],str(table))
            self.assertEqual(payload['args'][payload['args'].index('--policy.dir')+1],str(checkpoint))
            self.assertEqual(payload['cache'],str(cache));self.assertEqual(payload['stage'],'1')


if __name__=='__main__':unittest.main()
