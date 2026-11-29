"""Check delayed FINAL credit, exploration and ancestor-class isolation."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from loopahead.engine.final_tree_admission import FinalTreeAdmission


def receipt(branch, *, useful=0, outcome='ancestor_lost', evidence=None):
    return NS(branch=branch,evidence=evidence or {},outcome=outcome,reused={0},
        final_nodes=useful+1,final_reused=useful+1)


class FinalAdmissionTests(unittest.TestCase):
    def test_unproductive_completed_trees_skip_but_keep_probes(self):
        p=FinalTreeAdmission(warmup=2,probe_interval=3)
        for branch in [1,2]:
            self.assertTrue(p.should_launch(branch,{}));p.settled(receipt(branch))
        self.assertFalse(p.should_launch(3,{}))
        self.assertFalse(p.should_launch(4,{}))
        self.assertTrue(p.should_launch(5,{}))
        self.assertEqual(p.counts['probe'],1)

    def test_final_cached_nonroot_credit_recovers_after_context_changes(self):
        p=FinalTreeAdmission(warmup=1,probe_interval=1,window=2)
        p.should_launch(1,{});p.settled(receipt(1))
        self.assertTrue(p.should_launch(2,{}))
        p.settled(receipt(2,useful=4,outcome='complete'))
        self.assertTrue(p.should_launch(3,{}))
        self.assertEqual(p.counts['productive'],1)

    def test_local_agreement_and_uncached_final_nodes_give_no_credit(self):
        p=FinalTreeAdmission(warmup=1,probe_interval=10)
        p.should_launch(1,{})
        row=receipt(1,useful=10,outcome='complete');row.final_reused=1
        p.settled(row)
        self.assertEqual(p.counts['final_cached_nonroot'],0)
        self.assertFalse(p.should_launch(2,{}))

    def test_eos_censoring_is_not_a_failure_label(self):
        p=FinalTreeAdmission(warmup=1)
        p.should_launch(1,{})
        p.settled(receipt(1,outcome='censored'))
        self.assertTrue(p.should_launch(2,{}))
        self.assertEqual(p.counts['settled'],0)
        self.assertEqual(p.counts['censored_ignored'],1)

    def test_admission_class_is_preserved_until_delayed_settlement(self):
        p=FinalTreeAdmission(mode='ancestry',warmup=1)
        unknown={'unknown':2,'agreeing':0};confirmed={'unknown':0,'agreeing':1}
        snapshot=deepcopy(unknown)
        p.should_launch(1,unknown)
        p.settled(receipt(1,evidence=confirmed))
        self.assertFalse(p.should_launch(2,unknown))
        self.assertTrue(p.should_launch(3,confirmed))
        p.settled(receipt(3,useful=3,outcome='complete',evidence=confirmed))
        self.assertTrue(p.should_launch(4,confirmed))
        self.assertEqual(unknown,snapshot)

    def test_root_cache_alone_is_not_an_extra_tree_gain(self):
        p=FinalTreeAdmission(warmup=1)
        p.should_launch(1,{})
        row=receipt(1);row.reused=set();row.final_reused=0
        p.settled(row)
        self.assertFalse(p.should_launch(2,{}))

    def test_invalid_numeric_settings_are_rejected(self):
        for settings in [dict(minimum=float('nan')),dict(minimum=-1),dict(warmup=0),
                         dict(probe_interval=0),dict(window=1,warmup=2),dict(mode='future')]:
            with self.subTest(settings=settings),self.assertRaises(ValueError):FinalTreeAdmission(**settings)


if __name__=='__main__':unittest.main()
