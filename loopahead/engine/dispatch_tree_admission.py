"""Separate FINAL-yield thresholds for shared versus separate Core execution."""
from math import isfinite
from .final_tree_admission import FinalTreeAdmission


class DispatchTreeAdmission(FinalTreeAdmission):
    def __init__(self, *, mode='dispatch', joined_minimum=.25, **settings):
        if mode!='dispatch' or not isfinite(joined_minimum) or joined_minimum<0:
            raise ValueError('invalid dispatch-aware FINAL admission settings')
        super().__init__(mode='global',**settings)
        self.mode='dispatch'
        self.joined_minimum=float(joined_minimum)

    def key(self,evidence):
        return (int(bool(evidence.get('_joined',False))),0)

    def minimum_for(self,key):
        return self.joined_minimum if key[0] else self.minimum

    def should_launch(self,branch,evidence,*,joined=False):
        label='joined' if joined else 'standalone'
        self.counts[label+'_checked']+=1
        allowed=super().should_launch(branch,{**evidence,'_joined':joined})
        self.counts[label+('_allowed' if allowed else '_skipped')]+=1
        return allowed
