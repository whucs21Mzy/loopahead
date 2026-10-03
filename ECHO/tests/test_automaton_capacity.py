import unittest

from echo.automaton import Automaton


class AutomatonCapacityTest(unittest.TestCase):
    def test_lru_recycles_a_leaf_when_tail_is_internal(self):
        automaton = Automaton(32)
        automaton.init_logits(128, 8)
        automaton.update(
            list(range(128)),
            [[(token + offset + 1) % 128 for offset in range(8)] for token in range(128)],
        )
        for index in range(2000):
            pattern = [(index * 17 + offset * 29) % 128 for offset in range(4)]
            automaton.reset_to_root()
            automaton.insert(pattern)
            if index % 7 == 0:
                automaton.build()
                automaton.trans_tokens(pattern)
                automaton.retrieve(pattern[-1], 16)


if __name__ == "__main__":
    unittest.main()
