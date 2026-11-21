"""Timing labels must not disguise cold GT work or imply cached measurements."""
from types import SimpleNamespace
import unittest
from models.utils.training.conditional_step_timing import conditional_step_timing_suffix


class TimingTests(unittest.TestCase):
    def test_breakdown_and_consecutive_log_interval(self):
        args=SimpleNamespace(multi_condition_training=True,
            _autonomous_native_context_debug=dict(prepare_seconds=4.4))
        first=conditional_step_timing_suffix(args,dict(actual_encode_time_total=4.5),15.5,(0,0),0,now=10.)
        self.assertIn('GTprep=4.40s',first);self.assertIn('other=6.60s',first)
        self.assertNotIn('log_interval',first)
        second=conditional_step_timing_suffix(args,dict(actual_encode_time_total=4.5),15.5,(0,0),1,now=28.)
        self.assertIn('log_interval=18.00s',second)
        self.assertNotIn('log_interval',conditional_step_timing_suffix(args,{},1.,(1,0),0,now=50.))

    def test_missing_metrics_are_not_invented(self):
        args=SimpleNamespace(multi_condition_training=True)
        text=conditional_step_timing_suffix(args,{},1.,(0,0),0,now=1.)
        self.assertIn('GTprep=n/a',text);self.assertIn('Actual=n/a',text);self.assertIn('other=n/a',text)

    def test_false_route_is_untouched(self):
        args=SimpleNamespace(multi_condition_training=False)
        before=vars(args).copy()
        self.assertEqual(conditional_step_timing_suffix(args,{},1.,(0,0),0),'')
        self.assertEqual(vars(args),before)


if __name__=='__main__':unittest.main()
