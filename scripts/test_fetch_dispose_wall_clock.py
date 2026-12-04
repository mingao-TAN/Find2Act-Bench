"""Deadline counterexamples, including inference that never returns an action."""
import signal
import time
import unittest
from fetch_dispose_evaluator import Evaluator, Frame
from fetch_dispose_timing import WallClockBudget, WallClockExpired, wall_clock_protocol
from score_fetch_dispose import summarize


class WallClockTests(unittest.TestCase):
    def frame(self, sim_s, wall_s, inside=False):
        return Frame(time_s=sim_s,wall_time_s=wall_s,target_lift_m=0.,physical_grasp=False,
            inside=inside,geometry_inside=inside,released=True,linear_speed_m_s=0.,
            angular_speed_rad_s=0.,base_xy=(0.,0.))

    def evaluator(self):
        return Evaluator(completion_mode='target_inside',grasp_attempt_limit=None,max_wall_seconds=600.)

    def test_more_than_600_sim_seconds_can_succeed(self):
        self.assertTrue(self.evaluator().update(self.frame(900.,599.,True))['success'])

    def test_wall_deadline_not_sim_clock_controls_failure(self):
        result=self.evaluator().update(self.frame(100.,600.,False))
        self.assertTrue(result['done']);self.assertEqual(result['reason'],'wall_clock_timeout')

    def test_exact_deadline_success_but_late_containment_failure(self):
        self.assertTrue(self.evaluator().update(self.frame(10.,600.,True))['success'])
        self.assertFalse(self.evaluator().update(self.frame(10.,600.01,True))['success'])

    def test_missing_or_decreasing_wall_time_rejected(self):
        with self.assertRaises(ValueError):self.evaluator().update(self.frame(10.,None))
        e=self.evaluator();e.update(self.frame(10.,20.))
        with self.assertRaises(ValueError):e.update(self.frame(11.,19.))

    def test_blocked_policy_call_is_interrupted_and_alarm_restored(self):
        old=signal.getsignal(signal.SIGALRM);budget=WallClockBudget(.08)
        try:
            budget.start()
            with self.assertRaises(WallClockExpired):time.sleep(2.)
            self.assertLess(budget.elapsed(),1.)
        finally:budget.cancel()
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0],0.)
        self.assertEqual(signal.getsignal(signal.SIGALRM),old)

    def test_deadline_during_video_write_preserves_generator_for_final_frame(self):
        frames=[]
        def writer():
            while True:
                frame=yield
                time.sleep(.06)
                frames.append(frame)
        output=writer();next(output)
        budget=WallClockBudget(.03)
        try:
            budget.start()
            with self.assertRaises(WallClockExpired):
                with budget.finish_artifact_write():output.send('last_in_budget_frame')
        finally:budget.cancel()
        output.send('timeout_label_frame')
        self.assertEqual(frames,['last_in_budget_frame','timeout_label_frame'])
        output.close()

    def test_scoring_rejects_mixed_timing_and_late_success(self):
        source=dict(benchmark='test',protocol_version='old',completion_mode='target_inside',
            constraints=dict(max_sim_seconds=600.),rules={},test_scene_candidates=['a'],categories={'b':'b'})
        protocol=wall_clock_protocol(source,600.)
        recipes=dict(protocol=protocol,episodes=[dict(episode_id='a__b__1',scene='a',category='b')])
        row=dict(episode_id='a__b__1',mode='policy',benchmark='test',protocol_version='0.3-wall-rc',
            completion_mode='target_inside',status='finished',success=True,done=True,inside=True,
            geometry_inside=True,timing_mode='wall_clock',wall_time_limit_s=600.,wall_time_s=500.,sim_time_s=900.)
        self.assertEqual(summarize(recipes,[row])['overall']['success_rate'],1.)
        for change in [dict(wall_time_s=600.1),dict(timing_mode='simulation'),
                       dict(protocol_version='old'),dict(wall_time_limit_s=1200.)]:
            with self.assertRaises(ValueError):summarize(recipes,[dict(row,**change)])
        self.assertEqual(source['constraints']['max_sim_seconds'],600.)

if __name__=='__main__':unittest.main()
