from __future__ import annotations

import unittest

from nodes.ModelFamily import ModelFamily


class Anima:
    pass


class MOSSImage:
    pass


class FakePatcher:
    def __init__(self, base):
        self.model = base


class ModelFamilyTests(unittest.TestCase):
    def test_reports_the_base_model_class_of_a_patched_model(self):
        self.assertEqual(ModelFamily().family(FakePatcher(Anima())), ("Anima",))
        self.assertEqual(ModelFamily().family(FakePatcher(MOSSImage())), ("MOSSImage",))


if __name__ == "__main__":
    unittest.main()
