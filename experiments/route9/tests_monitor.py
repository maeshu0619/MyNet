"""Codecを実行せず、ログの実測対応・未測定表示・乱数不変性を確認する。"""
import copy
import csv
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from .monitor import TrainingMonitor,console_log,flatten


def fixture(root):
    settings=dict(steps_per_episode=16,clip=5.)
    (root/'settings.json').write_text(json.dumps(settings))
    (root/'protocol.json').write_text(json.dumps(dict(validation=[{},{}])))
    action=dict(phase=0,action={'family':'Count'},operations={'Add':2,'Prune':1},family_probability={'Count':1.})
    return settings,dict(metric=dict(update=1,episode=1,step_in_episode=1,seconds=3.,
        Actual_compression_percent=-2.,Actual_RD_loss=.1,Actor_loss=-.4,regularizer_loss=0.,
        PG_l2=.3,gradient_before_clip=.3,gradient_after_clip=.3,parameter_update_l2=.001,
        reward=-.1,root_reward=-.05,follow_gain=-.05,part_gradient_l2={'Root':.3},
        curriculum=dict(phase=2,temperature=2.,epsilon=.225,count_width=.025),
        sampling=dict(phase=1,temperature=2.5,epsilon=.3,count_width=.04)),
        rollout=dict(source='toy',dataset='toy',voxel=2.,actions=[action],
            final=dict(bits=98,d1_psnr=40.,d2_psnr=41.),root_result=dict(d1_psnr=40.,d2_psnr=41.)))


class Tests(unittest.TestCase):
    def test_episode_end_always_renders_even_with_different_plot_interval(self):
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);settings,record=fixture(root);settings['steps_per_episode']=3
            (root/'settings.json').write_text(json.dumps(settings));monitor=TrainingMonitor(root,plot_every=1000)
            monitor.render=Mock()
            for update,loss in enumerate((-1.,-3.,-8.),1):
                value=copy.deepcopy(record);value['metric'].update(update=update,step_in_episode=update,Actual_compression_percent=loss)
                monitor.record_step(value)
                self.assertEqual(monitor.render.call_count,2 if update==3 else 1)
                self.assertEqual(monitor.episode_rows()[0]['complete'],update==3)
            self.assertEqual(monitor.episode_rows()[0]['mean_Actual_compression_percent'],-4.)
            value=copy.deepcopy(record);value['metric'].update(update=4,episode=2,step_in_episode=1)
            monitor.record_step(value);self.assertFalse(monitor.episode_rows()[1]['complete'])
            self.assertEqual(monitor.render.call_count,2)

    def test_console_uses_wall_time_and_separate_compute_time(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);cfg,record=fixture(root);record['metric']['wall_seconds']=7.25
            monitor=TrainingMonitor(root,plots=False);row=flatten(record,cfg)
            text=monitor.text(row);self.assertIn('Epi1/Step1:7.2500s',text);self.assertIn('Compute=3.0000s',text)

    def test_flatten_keeps_rate_and_rd_separate_without_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            cfg,record=fixture(Path(td));before=copy.deepcopy(record);row=flatten(record,cfg)
            self.assertEqual(record,before);self.assertEqual(row['Actual_compression_percent'],-2.)
            self.assertEqual(row['Actual_RD_loss'],.1);self.assertEqual(row['Add'],2)
            self.assertEqual(row['sampled_phase'],1);self.assertEqual(row['next_phase'],2)

    def test_step_logs_csv_status_and_saved_history_without_overwriting_log(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,record=fixture(root);monitor=TrainingMonitor(root,plots=False)
            monitor.record_step(record)
            with (root/'monitor/training.csv').open() as stream:row=next(csv.DictReader(stream))
            self.assertEqual(float(row['PG_l2']),.3)
            state=json.loads((root/'monitor/status.json').read_text())
            self.assertEqual(state['nonzero_parameter_updates'],1)
            path=root/'steps/000001';path.mkdir(parents=True);(path/'measurement.json').write_text(json.dumps(record))
            log=root/'monitor/training.log';before=log.read_bytes()
            TrainingMonitor(root,plots=False).backfill();self.assertEqual(log.read_bytes(),before)

    def test_partial_or_diagnostic_validation_is_not_formal_bd(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);fixture(root);folder=root/'validation/full';folder.mkdir(parents=True)
            rows=[dict(method='Network',metric='d1',interpolator='akima',formal_BD=-4.,valid=2,total=2),
                dict(method='Network',metric='d2',interpolator='akima',formal_BD=-9.,valid=1,total=2)]
            (folder/'summary.json').write_text(json.dumps(dict(checkpoint='steps/000001/checkpoint.pth',tag='full',summary=rows)))
            folder=root/'validation/diagnostic';folder.mkdir();(folder/'summary.json').write_text(json.dumps(
                dict(checkpoint='steps/000002/checkpoint.pth',tag='diagnostic',summary=None)))
            monitor=TrainingMonitor(root,plots=False)
            self.assertEqual(monitor.validation[0]['BD_rate'],-4.)
            self.assertIsNone(monitor.validation[1]['BD_rate']);self.assertEqual(monitor.validation[1]['valid_subset_BD'],-9.)
            self.assertEqual(len(monitor.validation),2)

    def test_plotting_preserves_random_states_and_model_values(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,record=fixture(root);monitor=TrainingMonitor(root,plots=False);monitor.record_step(record)
            model=torch.nn.Linear(2,1);before=copy.deepcopy(model.state_dict())
            random.seed(7);np.random.seed(8);torch.manual_seed(9)
            states=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
            from unittest.mock import patch
            import matplotlib.pyplot as plt
            monitor.plots=True
            with patch('matplotlib.pyplot.subplots',wraps=plt.subplots) as subplots:
                monitor.render()
            self.assertGreaterEqual(len(subplots.call_args_list),7)
            self.assertTrue(all(call.args[1]==1 for call in subplots.call_args_list))
            self.assertEqual(random.getstate(),states[0]);self.assertTrue(np.array_equal(np.random.get_state()[1],states[1][1]))
            self.assertEqual(np.random.get_state()[2:],states[1][2:]);self.assertTrue(torch.equal(torch.get_rng_state(),states[2]))
            for k,v in model.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
            for name in ('losses','episode_losses','operations','gradients','validation','timing','quality_exploration'):
                self.assertGreater((root/'monitor'/(name+'.png')).stat().st_size,1000)

    def test_console_captures_errors_and_restores_stdout(self):
        import sys
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);before=sys.stdout
            with self.assertRaisesRegex(ValueError,'diagnostic error'):
                with console_log(root):
                    print('startup');raise ValueError('diagnostic error')
            self.assertIs(sys.stdout,before)
            text=(root/'monitor/console.log').read_text();self.assertIn('startup',text);self.assertIn('diagnostic error',text)

    def test_monitor_command_does_not_call_setup_or_training(self):
        from unittest.mock import patch
        from .run import main
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);fixture(root)
            with patch('experiments.route9.run.setup',side_effect=AssertionError('setup不要')),patch(
                    'experiments.route9.streaming.train',side_effect=AssertionError('訓練禁止')):
                main(['--stage','monitor','--run-root',str(root),'--no-live-plots'])
            self.assertEqual(json.loads((root/'monitor/status.json').read_text())['completed_optimizer_updates'],0)


if __name__=='__main__':unittest.main()
