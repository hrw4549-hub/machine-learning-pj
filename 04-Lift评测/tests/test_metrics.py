"""Metric boundary checks independent of simulator / policy implementations."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_handoff import check_episodes


class MetricBoundaryTests(unittest.TestCase):
    def check(self, heights, status, completion, first, longest, mean_steps=None):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            episode=dict(episode=0,status=status,steps=len(heights),completion_steps=completion,
                         first_height_success_step=first,max_consecutive_success_steps=longest)
            summary=dict(complete=True,planned_episodes=1,executed_episodes=1,
                         successes=int(status=='success'),success_rate=float(status=='success'),
                         completion_steps_mean_success_only=mean_steps)
            for name,obj in [('episodes',[episode]),('summary',summary),
                             ('protocol',dict(height_margin_m=.04,hold_steps=20,horizon=400))]:
                (d/(name+'.json')).write_text(json.dumps(obj),encoding='utf-8')
            trace=[dict(episode=0,step=i+1,height_above_table_m=h) for i,h in enumerate(heights)]
            (d/'trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trace),encoding='utf-8')
            return check_episodes(d)['errors']

    def test_exact_height_boundary_does_not_count(self):
        self.assertEqual(self.check([.04]*20,'timeout',None,None,0),[])

    def test_twenty_consecutive_steps_are_required(self):
        self.assertEqual(self.check([.05]*19,'timeout',None,1,19),[])
        self.assertEqual(self.check([.05]*20,'success',20,1,20,20),[])

    def test_height_drop_resets_hold_counter(self):
        self.assertEqual(self.check([.05]*19+[.03]+[.05]*19,'timeout',None,1,19),[])

    def test_false_success_and_zero_step_mean_are_rejected(self):
        self.assertTrue(self.check([.05]*19,'success',19,1,19,19))
        self.assertTrue(self.check([.03]*20,'timeout',None,None,0,0))


if __name__=='__main__':
    unittest.main()
