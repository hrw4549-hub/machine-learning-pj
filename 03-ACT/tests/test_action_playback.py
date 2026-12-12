import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("action_playback", Path(__file__).resolve().parents[1]/"scripts/record_action_playback.py")
playback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(playback)


class ActionPlaybackChecks(unittest.TestCase):
    def test_fixed_first_success_and_timeout_in_original_order(self):
        rows = [{"status":"timeout","id":0},{"status":"success","id":1},{"status":"success","id":2},{"status":"timeout","id":3}]
        self.assertEqual([x["id"] for x in playback.first_cases(rows)], [1,0])
        with self.assertRaises(ValueError):
            playback.first_cases([{"status":"success"}])

    def test_exact_threshold_resets_streak_and_substantial_mismatch_rejected(self):
        expected = {"step":3,"height_above_table_m":.04,"reward":0.,"height_success":False,"success_streak":0}
        self.assertEqual(playback.compare_step(expected,.04,0.,19),0)
        with self.assertRaises(ValueError):
            playback.compare_step(expected,.05,0.,19)
        with self.assertRaises(ValueError):
            playback.compare_step(expected,float('nan'),0.,19)
        expected.update(height_above_table_m=.05,height_success=True,success_streak=20)
        self.assertEqual(playback.compare_step(expected,.05,0.,19),20)


if __name__ == '__main__':
    unittest.main()
