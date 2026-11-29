"""Skip low-yield q1 trees using only earlier ordered FINAL receipts.

Skipping leaves the root on the existing ordinary q1 path. A periodic full
tree probe allows recovery after context changes. Censored trees supply no
negative label. The policy changes neither target iterations nor KV validity.
"""
from collections import Counter, OrderedDict, defaultdict, deque
from math import isfinite


class FinalTreeAdmission:
    def __init__(self, *, mode='global', minimum=1., warmup=6, window=16,
                 probe_interval=8, max_offers=4096):
        if (mode not in ('global','ancestry') or not isfinite(minimum) or minimum<0
                or any(type(v) is not int or v<1 for v in (warmup,window,probe_interval,max_offers))
                or window<warmup):
            raise ValueError('invalid FINAL tree admission settings')
        self.mode,self.minimum=mode,float(minimum)
        self.warmup,self.interval,self.maximum=warmup,probe_interval,max_offers
        self.samples=defaultdict(lambda:deque(maxlen=window))
        self.weak=Counter()
        self.offers=OrderedDict()
        self.counts=Counter()

    def key(self,evidence):
        if self.mode=='global':return (0,0)
        return (min(2,int(evidence.get('unknown',0))),int(evidence.get('agreeing',0)>0))

    def minimum_for(self,key):
        return self.minimum

    def should_launch(self,branch,evidence):
        key=self.key(evidence)
        samples=self.samples[key]
        self.counts['checked']+=1
        if len(samples)<self.warmup:
            allowed,reason=True,'warmup'
        elif sum(samples)/len(samples)>=self.minimum_for(key):
            allowed,reason=True,'productive'
        else:
            self.weak[key]+=1
            allowed=self.weak[key]%self.interval==0
            reason='probe' if allowed else 'skipped'
        self.counts[reason]+=1
        if allowed:
            self.counts['allowed']+=1
            self.offers[branch]=key
            self.offers.move_to_end(branch)
            while len(self.offers)>self.maximum:self.offers.popitem(last=False)
        return allowed

    def settled(self,cohort):
        key=self.offers.pop(cohort.branch,self.key(cohort.evidence))
        if cohort.outcome=='censored':
            self.counts['censored_ignored']+=1
            return
        # Count actual reused q1 states that subsequently reached ordered FINAL.
        # A root is also computed by ordinary q1; it is not an extra tree gain.
        root_used=int(0 in cohort.reused and cohort.final_nodes>0)
        useful=max(0,cohort.final_reused-root_used)
        self.samples[key].append(useful)
        self.counts['settled']+=1
        self.counts['final_cached_nonroot']+=useful
        self.counts['ancestor_lost']+=cohort.outcome=='ancestor_lost'

    def metrics(self):
        return {**{'q1_tree_final_admission_'+k:v for k,v in self.counts.items()},
                'q1_tree_final_admission_enabled':1}
