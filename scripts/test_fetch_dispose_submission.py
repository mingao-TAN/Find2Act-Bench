import copy
import unittest
from score_fetch_dispose import summarize
from fetch_dispose_tracks import protocol_for_track, normalize_track, track_name


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.recipes=dict(protocol=dict(benchmark="test",protocol_version="1",completion_mode="target_inside",
            constraints=dict(max_sim_seconds=600),test_scene_candidates=["a"],categories={"b":"b"}),
            episodes=[dict(episode_id=f"a__b__{i}",scene="a",category="b") for i in [1,2]])
        self.result=dict(episode_id="a__b__1",benchmark="test",protocol_version="1",completion_mode="target_inside",
                         mode="policy",status="finished",done=True,inside=True,geometry_inside=True,success=True,sim_time_s=10.)

    def test_missing_episode_counts_as_failure(self):
        report=summarize(self.recipes,[self.result])["overall"]
        self.assertEqual(report["success_rate"],.5)
        self.assertEqual(report["missing"],1)

    def test_repeated_best_run_selection_rejected(self):
        with self.assertRaises(ValueError):summarize(self.recipes,[self.result,self.result])

    def test_load_tests_are_not_submissions(self):
        row=copy.deepcopy(self.result);row["mode"]="smoke"
        with self.assertRaises(ValueError):summarize(self.recipes,[row])

    def test_late_or_partial_containment_is_not_success(self):
        for changes in [dict(sim_time_s=600.1),dict(geometry_inside=False)]:
            row=dict(self.result,**changes)
            with self.assertRaises(ValueError):summarize(self.recipes,[row])

    def track_case(self, track):
        recipes=copy.deepcopy(self.recipes)
        recipes['protocol']['rules']={}
        recipes['protocol']=protocol_for_track(recipes['protocol'],track)
        protocol=recipes['protocol']
        row=dict(self.result,benchmark=protocol['benchmark'],protocol_version=protocol['protocol_version'],
                 completion_mode=protocol['completion_mode'],timing_mode='wall_clock',
                 wall_time_limit_s=protocol['constraints']['max_wall_seconds'],wall_time_s=500.,
                 grasp={'right':True},lift_m=.11,grasp_hold_seconds=2.)
        return recipes,row

    def test_public_track_names_preserve_scoring_compatibility(self):
        for name,legacy in [('V1','easy'),('V2','hard')]:
            recipes,_=self.track_case(legacy)
            self.assertEqual(normalize_track(name),legacy)
            self.assertEqual(track_name(legacy),name)
            self.assertEqual(protocol_for_track(recipes['protocol'],name),recipes['protocol'])

    def test_easy_requires_current_physical_grasp_lift_and_two_second_hold(self):
        recipes,row=self.track_case('easy')
        self.assertEqual(summarize(recipes,[row])['overall']['successes'],1)
        for changes in [dict(grasp={'right':False}),dict(lift_m=.09),
                        dict(grasp_hold_seconds=1.99),dict(wall_time_s=600.1)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                summarize(recipes,[dict(row,**changes)])

    def test_hard_accepts_inside_between_600_and_1000_wall_seconds(self):
        recipes,row=self.track_case('hard')
        row['wall_time_s']=900.
        self.assertEqual(summarize(recipes,[row])['overall']['successes'],1)
        with self.assertRaises(ValueError):summarize(recipes,[dict(row,wall_time_s=1000.1)])


if __name__=="__main__":unittest.main()
