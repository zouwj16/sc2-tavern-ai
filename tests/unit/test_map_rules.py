import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.data.map_rules import assemble, symbols_for, verify


class MapRuleTests(unittest.TestCase):
    def test_symbols_never_decode_literals_comments_or_auto_variables(self):
        encoded = 'gf_E5BC82E5B8B8'
        source = 'void '+encoded+' () {} // '+encoded+'\nstring s="'+encoded+'"; autoE5BC82E5B8B8_x = 0;'
        self.assertEqual(symbols_for(source), {encoded: 'gf_异常'})
        self.assertEqual(symbols_for('// '+encoded+'\n"'+encoded+'"'), {})

    def fixture(self, root):
        repo = root/'repo'
        folder = repo/'rules/versions/test'
        folder.mkdir(parents=True)
        lock = repo/'requirements/lock.txt'
        lock.parent.mkdir()
        lock.write_bytes(b'public-package==1.0\n')
        script = folder/'extracted/MapScript.galaxy'
        script.parent.mkdir()
        script.write_bytes(b'void InitGlobals () {}\r\n')
        analysis = folder/'analysis/symbols.json'
        analysis.parent.mkdir()
        analysis.write_bytes(b'{}')
        entries = [{'path': p.relative_to(folder).as_posix(), 'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in [script, analysis]]
        manifest = {'version':'test', 'map_sha256':'fixture', 'map_runtime_equivalence':'not_tested', 'files':entries, 'payload_sha256':hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest(), 'software_profile':{'requirements':'requirements/lock.txt', 'requirements_sha256':hashlib.sha256(lock.read_bytes()).hexdigest()}, 'required_external_data':['dependencies/official/natives.galaxy']}
        (folder/'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        return repo, folder

    def test_missing_official_data_does_not_create_fabricated_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo, folder = self.fixture(root)
            output = root/'runtime'
            with self.assertRaisesRegex(ValueError, 'Missing external game data'):
                assemble(folder, output, root/'external-dependencies', repo=repo)
            self.assertFalse(output.exists())

    def test_assembly_keeps_original_bytes_and_rejects_changed_rules_or_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo, folder = self.fixture(root)
            dependencies = root/'dependencies'
            native = dependencies/'official/natives.galaxy'
            native.parent.mkdir(parents=True)
            native.write_bytes(b'const int TEST = 1;\r\n')
            output = root/'runtime'
            result = assemble(folder, output, dependencies, repo=repo)
            self.assertEqual((output/'extracted/MapScript.galaxy').read_bytes(), b'void InitGlobals () {}\r\n')
            self.assertEqual((output/'dependencies/official/natives.galaxy').read_bytes(), native.read_bytes())
            self.assertFalse(result['training_ready'])
            lock = repo/'requirements/lock.txt'
            lock.write_bytes(b'public-package==2.0\n')
            self.assertIn('dependency lock changed', verify(folder, repo)[0]['failures'])
            (folder/'extracted/MapScript.galaxy').write_bytes(b'changed')
            self.assertIn('extracted/MapScript.galaxy', verify(folder, repo)[0]['failures'])


if __name__ == '__main__':
    unittest.main()
