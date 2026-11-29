"""CPU metadata proof for unbiased reuse of sampled q1 tree rows."""


def validate_sampling_tree(tree):
    """Each prefix has one child per token, so longest-match cannot cherry-pick.

    Duplicate copies of a prefix with independent RNG draws would let a
    longest-path selector prefer a lucky future draw and bias its proposal.
    Native tree builders deduplicate; reject malformed/custom trees explicitly.
    """
    children, parents = {}, {}
    for path in tree.paths:
        if not path or path[0] != 0:
            raise ValueError('sampled q1 tree must have a single anchored root')
        for parent, child in zip(path,path[1:]):
            key = parent,tree.tokens[child]
            if children.setdefault(key,child) != child or parents.setdefault(child,parent) != parent:
                raise ValueError('sampled q1 tree has duplicate prefixes or inconsistent ancestry')
