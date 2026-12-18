import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from course_runs import new_output, latest_output
from scripts.learning_practice import report, write_new


class LearningReportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.study = Path(self.temp.name)
        self.condition = {'id': 'test_00', 'policy_seed': 9100, 'light_scale': .85}

    def pi05(self, label, status='completed', steps=10):
        run = new_output(self.study/'evaluation'/('pi05_'+label))
        files = {
            'study_protocol.json': {'test_conditions': [self.condition]},
            'condition.json': {'placement_authority': 'protocol', 'action_steps': steps, 'carton_mass_kg': .12},
            'summary.json': {'status': status, 'results': [{'episode': 0, 'seed': 9100,
                'condition': self.condition, 'success': False, 'reason': 'action budget'}]},
        }
        for name, data in files.items():
            (run/name).write_text(json.dumps(data))
        run.with_name(run.name+'_condition.json').write_text(json.dumps(
            {'test_conditions': [self.condition], 'action_steps': steps}))
        return run

    def generate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            report(self.study)
        with latest_output(self.study/'comparison.csv').open() as stream:
            return list(csv.DictReader(stream))

    def test_three_rounds_only_latest_and_preserve_prior_csv(self):
        self.pi05('before'); self.pi05('after'); self.generate()
        first = (self.study/'comparison.csv').read_bytes()
        for _ in range(2): self.pi05('before'); self.pi05('after')
        rows = self.generate()
        self.assertEqual({r['run'] for r in rows}, {'pi05_before__run003', 'pi05_after__run003'})
        self.assertEqual((self.study/'comparison.csv').read_bytes(), first)
        self.assertEqual(len(rows), 2)

    def test_reserved_latest_never_falls_back(self):
        self.pi05('before'); self.pi05('after')
        new_output(self.study/'evaluation/pi05_after', create=False)
        with self.assertRaisesRegex(ValueError, 'incomplete'): self.generate()
        self.assertFalse((self.study/'comparison.csv').exists())

    def test_stopped_or_partial_latest_is_not_complete(self):
        self.pi05('before'); self.pi05('after')
        for status in ['starting', 'running', 'stopped']:
            self.pi05('after', status)
            with self.assertRaisesRegex(ValueError, 'incomplete'): self.generate()
        run = self.pi05('after')
        data = json.loads((run/'summary.json').read_text()); data['results'] = []
        (run/'summary.json').write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'incomplete'): self.generate()

    def test_mismatched_conditions_rejected_but_physical_failure_is_valid(self):
        self.pi05('before'); self.pi05('after', status='failed')
        self.assertEqual(len(self.generate()), 2)
        self.pi05('after', steps=5)
        with self.assertRaisesRegex(ValueError, 'conditions differ'): self.generate()

    def test_scene_changes_cannot_be_compared(self):
        self.pi05('before'); run = self.pi05('after')
        scene = json.loads((run/'condition.json').read_text())
        scene['carton_mass_kg'] = .5
        (run/'condition.json').write_text(json.dumps(scene))
        with self.assertRaisesRegex(ValueError, 'conditions differ'): self.generate()

    def test_live_protocol_returns_the_new_file(self):
        base = self.study/'live_after_protocol.json'
        for case in range(3):
            path = write_new(base, {'case': case})
            self.assertEqual(json.loads(path.read_text()), {'case': case})
        self.assertEqual(json.loads(base.read_text()), {'case': 0})

    def test_g1_before_after_recipe_mismatch(self):
        for label, seed in [('before', 1), ('after', 2)]:
            run = new_output(self.study/'evaluation'/('g1_development_'+label+'_normal'))
            recipe = {'seed': seed}
            (run/'recipe.json').write_text(json.dumps({'trials': [recipe]}))
            (run/'summary.json').write_text(json.dumps({'status': 'completed', 'trials': [
                {'trial': 0, 'recipe': recipe, 'success': False, 'reason': 'action budget'}]}))
        with self.assertRaisesRegex(ValueError, 'recipes differ'): self.generate()


if __name__ == '__main__': unittest.main()
