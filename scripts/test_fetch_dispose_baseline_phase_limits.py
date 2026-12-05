"""Organizer baseline-specific checks; core benchmark tests are independent."""
from types import SimpleNamespace
import unittest


class BaselinePhaseLimitTests(unittest.TestCase):
    def test_disabled_phase_limits_allow_search_and_vla_to_continue(self):
        import numpy as np
        import torch
        from fetch_dispose_ukgnav_pi05 import Policy
        p=Policy.__new__(Policy)
        p.config={'stage_time_limits_enabled':False};p.step=0;p.stage_time=0.
        p.nav_anchor=np.zeros(2);p.nav_progress_time=0.;p.indices={'base':[0,1,2]}
        p.hold=np.zeros(23);p.last_action=p.hold.copy()
        p.navigation_action=lambda observation:(p.hold.copy(),False)
        p.inferred_grasp=lambda observation:None
        p.policy_input=lambda observation:{}
        p.client=SimpleNamespace(forward=lambda batch:torch.zeros((1,23)))
        p.vla_steps=1
        observation={'time_s':10000.,'relative_odometry':np.zeros(3)}
        for stage in ['SEARCH TARGET','SEARCH BIN','VLA GRASP','VLA DISPOSE']:
            p.stage=stage
            result=p.act(observation)
            self.assertFalse(result.get('stop',False),stage)
            self.assertEqual(result['phase'],stage)


if __name__=='__main__':unittest.main()
