"""Prevent a preserved old adapted alias from silently selecting another model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from factory.g1_model_selection import resolve_checkpoint,verify_release_identity


class ReleaseSelectionTest(unittest.TestCase):
    def checkpoint(self,path):
        path.mkdir(parents=True)
        for name in ['config.json','processor_config.json','statistics.json','embodiment_id.json']:
            (path/name).write_text('{}')
        (path/'model.safetensors').write_bytes(b'fixture only')
        return path

    def test_old_alias_does_not_mask_missing_release(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old=self.checkpoint(root/'course/models/groot_adapted')
            with self.assertRaises(FileNotFoundError):resolve_checkpoint(root)
            self.assertEqual(resolve_checkpoint(root,checkpoint=str(old)),old)
            self.assertTrue((old/'model.safetensors').exists())

    def test_release_is_selected_without_changing_old_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            old=self.checkpoint(root/'course/models/groot_adapted')
            release=self.checkpoint(root/'models/groot_factory_checkpoint1500')
            self.assertEqual(resolve_checkpoint(root),release)
            self.assertEqual((old/'model.safetensors').read_bytes(),b'fixture only')

    def test_default_release_requires_exact_weights(self):
        identity=json.loads((ROOT/'configs/groot_factory_release.json').read_text())['weights_sha256']
        verify_release_identity(ROOT,identity)
        wrong=dict(identity);wrong[next(iter(wrong))]='wrong'
        with self.assertRaises(ValueError):verify_release_identity(ROOT,wrong)
        with self.assertRaises(ValueError):verify_release_identity(ROOT,{'legacy_two_shards':'old'})


if __name__=='__main__':unittest.main()
