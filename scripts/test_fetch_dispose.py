"""Counterexample tests for benchmark acceptance, not simulated success claims."""
import dataclasses
import unittest
from fetch_dispose_catalog import stable_seed
from fetch_dispose_evaluator import Evaluator, Frame


class ScoringTests(unittest.TestCase):
    def frame(self, tick, **kwargs):
        defaults = dict(time_s=tick/30, target_lift_m=.15, physical_grasp=True,
                        inside=False, geometry_inside=False, released=False,
                        linear_speed_m_s=0., angular_speed_rad_s=0., base_xy=(0.,0.))
        defaults.update(kwargs)
        return Frame(**defaults)

    def picked(self):
        evaluator = Evaluator()
        for i in range(35): evaluator.update(self.frame(i))
        evaluator.update(self.frame(35, base_xy=(1.,0.)))
        return evaluator

    def place(self, evaluator, **overrides):
        for i in range(36, 70):
            kwargs = dict(physical_grasp=False, inside=True, geometry_inside=True,
                          released=True, base_xy=(1.,0.), stop=i == 69)
            kwargs.update(overrides)
            result = evaluator.update(self.frame(i, **kwargs))
        return result

    def test_full_sequence(self):
        self.assertTrue(self.place(self.picked())["success"])

    def test_drop_only_is_not_success(self):
        self.assertFalse(self.place(Evaluator())["success"])

    def test_held_over_bin_is_not_success(self):
        self.assertFalse(self.place(self.picked(), physical_grasp=True, released=False)["success"])

    def test_rim_false_positive(self):
        self.assertFalse(self.place(self.picked(), geometry_inside=False)["success"])

    def test_moving_object_is_not_success(self):
        self.assertFalse(self.place(self.picked(), linear_speed_m_s=.2)["success"])

    def test_placement_must_remain_continuous(self):
        e = self.picked()
        for i in range(36, 65):
            e.update(self.frame(i, physical_grasp=False, inside=True, geometry_inside=True, released=True))
        e.update(self.frame(65, physical_grasp=False, inside=False, released=True))
        result = e.update(self.frame(66, physical_grasp=False, inside=True, geometry_inside=True, released=True, stop=True))
        self.assertFalse(result["success"])

    def test_pose_mutation_invalidates(self):
        result = self.picked().update(self.frame(36, state_mutated=True))
        self.assertEqual(result["reason"], "forbidden_state_mutation")

    def test_second_attempt_fails_single_attempt_track(self):
        result = self.picked().update(self.frame(36, grasp_attempt_count=2))
        self.assertEqual(result["reason"], "grasp_attempt_limit_exceeded")

    def test_missing_frames_cannot_establish_stability(self):
        e = self.picked()
        e.update(self.frame(36, physical_grasp=False, inside=True, geometry_inside=True, released=True))
        result = e.update(self.frame(100, physical_grasp=False, inside=True, geometry_inside=True, released=True, stop=True))
        self.assertFalse(result["success"])

    def test_nonfinite_and_backwards_time_rejected(self):
        e = self.picked()
        with self.assertRaises(ValueError): e.update(self.frame(36, target_lift_m=float("nan")))
        with self.assertRaises(ValueError): e.update(self.frame(30))

    def test_scene_and_category_change_layout_seed(self):
        self.assertEqual(stable_seed("a","b",101), stable_seed("a","b",101))
        self.assertEqual(len({stable_seed(s,c,k) for s in "abcde" for c in "ABCDE" for k in [101,202,303,404]}), 100)

    def inside_evaluator(self):
        return Evaluator(completion_mode="target_inside", grasp_attempt_limit=None)

    def test_target_inside_ends_immediately_without_lift_release_or_stop(self):
        result=self.inside_evaluator().update(self.frame(1, target_lift_m=0., physical_grasp=True,
            inside=True, geometry_inside=True, released=False, stop=False, grasp_attempt_count=3))
        self.assertTrue(result["success"])
        self.assertTrue(result["done"])
        self.assertFalse(result["pick_confirmed"])

    def test_inside_requires_full_geometry_not_rim_overlap(self):
        result=self.inside_evaluator().update(self.frame(1, inside=True, geometry_inside=False))
        self.assertFalse(result["success"])

    def test_correct_pair_inside_required(self):
        result=self.inside_evaluator().update(self.frame(1, inside=False, geometry_inside=True))
        self.assertFalse(result["success"])

    def test_inside_at_deadline_succeeds(self):
        result=self.inside_evaluator().update(self.frame(18000, inside=True, geometry_inside=True))
        self.assertTrue(result["success"])

    def test_inside_after_deadline_fails(self):
        result=self.inside_evaluator().update(self.frame(18001, inside=True, geometry_inside=True))
        self.assertFalse(result["success"])
        self.assertEqual(result["reason"], "timeout")

    def hold_evaluator(self, **kwargs):
        return Evaluator(completion_mode="grasp_lift_hold",grasp_attempt_limit=None,**kwargs)

    def test_easy_requires_two_sim_seconds_and_ends_without_inside_or_stop(self):
        e=self.hold_evaluator()
        for tick in range(60):
            self.assertFalse(e.update(self.frame(tick,target_lift_m=.10))["done"])
        result=e.update(self.frame(60,target_lift_m=.10))
        self.assertTrue(result["success"]);self.assertTrue(result["done"])
        self.assertAlmostEqual(result["grasp_hold_seconds"],2.)

    def test_easy_drop_or_low_lift_restarts_the_entire_hold(self):
        for invalid in [dict(physical_grasp=False),dict(target_lift_m=.0999)]:
            with self.subTest(invalid=invalid):
                e=self.hold_evaluator()
                for tick in range(57):e.update(self.frame(tick))
                result=e.update(self.frame(57,**invalid))
                self.assertFalse(result["success"]);self.assertEqual(result["grasp_hold_seconds"],0.)
                for tick in range(58,118):
                    self.assertFalse(e.update(self.frame(tick))["done"])
                self.assertTrue(e.update(self.frame(118))["success"])

    def test_easy_missing_frames_restart_the_hold(self):
        e=self.hold_evaluator()
        for tick in range(31):e.update(self.frame(tick))
        result=e.update(self.frame(90))
        self.assertFalse(result["done"]);self.assertEqual(result["grasp_hold_seconds"],0.)
        for tick in range(91,150):
            self.assertFalse(e.update(self.frame(tick))["done"])
        self.assertTrue(e.update(self.frame(150))["success"])

    def test_easy_historical_pick_flag_cannot_replace_current_hold(self):
        e=self.hold_evaluator(max_wall_seconds=600.)
        e.pick_confirmed=True;e.pick_base=(0.,0.)
        result=e.update(self.frame(0,physical_grasp=False,wall_time_s=600.))
        self.assertFalse(result["success"]);self.assertEqual(result["grasp_hold_seconds"],0.)
        self.assertEqual(result["reason"],"wall_clock_timeout")

    def test_easy_two_second_hold_at_600_succeeds_but_after_600_fails(self):
        for offset,success in [(598.,True),(598.001,False)]:
            with self.subTest(offset=offset):
                e=self.hold_evaluator(max_wall_seconds=600.)
                for tick in range(60):
                    self.assertFalse(e.update(self.frame(tick,wall_time_s=offset+tick/30))["done"])
                result=e.update(self.frame(60,wall_time_s=offset+2.))
                self.assertEqual(result["success"],success);self.assertTrue(result["done"])
                self.assertAlmostEqual(result["grasp_hold_seconds"],2.)
                self.assertEqual(result["reason"],"success" if success else "wall_clock_timeout")


if __name__ == "__main__":
    unittest.main()
