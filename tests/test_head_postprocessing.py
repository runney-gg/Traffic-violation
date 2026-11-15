"""Head duplicate suppression checks independent of models and tracking."""

import itertools
from types import SimpleNamespace
import unittest

from src.head_postprocessing import same_head, select_head_detections


def head(label="helmet", confidence=0.8, box=(10, 10, 30, 30)):
    return SimpleNamespace(label=label, confidence=confidence, box=box)


class TestSameHead(unittest.TestCase):
    def test_ordinary_iou_overlap_is_symmetric(self):
        first, second = (0, 0, 20, 20), (2, 2, 22, 22)
        self.assertTrue(same_head(first, second))
        self.assertTrue(same_head(second, first))

    def test_centered_nested_box_is_duplicate_despite_low_iou(self):
        outer, inner = (0, 0, 40, 40), (15, 15, 25, 25)
        self.assertTrue(same_head(outer, inner))
        self.assertTrue(same_head(inner, outer))

    def test_nested_edge_box_is_not_a_duplicate(self):
        outer, neighboring_head = (0, 0, 40, 40), (0, 0, 10, 10)
        self.assertFalse(same_head(outer, neighboring_head))
        self.assertFalse(same_head(neighboring_head, outer))

    def test_adjacent_heads_survive(self):
        self.assertFalse(same_head((0, 0, 20, 20), (15, 0, 35, 20)))

    def test_nested_rule_needs_ninety_percent_coverage(self):
        self.assertFalse(same_head((0, 0, 20, 20), (-10, -10, 30, 15), nms_iou=0.9))

    def test_invalid_geometry_is_never_a_match(self):
        valid = (0, 0, 20, 20)
        for invalid in ((0, 0, 0, 20), (20, 0, 0, 20),
                        (0, 0, float("nan"), 20), (0, 0, float("inf"), 20)):
            with self.subTest(invalid=invalid):
                self.assertFalse(same_head(valid, invalid))
                self.assertFalse(same_head(invalid, valid))


class TestSelectHeadDetections(unittest.TestCase):
    def test_stronger_class_wins_independent_of_order(self):
        stronger, weaker = head("helmet", 0.9), head("no_helmet", 0.8)
        for order in itertools.permutations([stronger, weaker]):
            self.assertEqual(select_head_detections(order), [stronger])

    def test_equal_opposite_classes_abstain_independent_of_order(self):
        for order in itertools.permutations([head(), head("no_helmet")]):
            self.assertEqual(select_head_detections(order), [])

    def test_float_tolerance_abstains_but_does_not_add_a_score_margin(self):
        self.assertEqual(select_head_detections([head(), head("no_helmet", 0.8000005)]), [])
        stronger = head("no_helmet", 0.800002)
        self.assertEqual(select_head_detections([head(), stronger]), [stronger])

    def test_unrelated_score_cannot_split_a_local_tie(self):
        unrelated = head("helmet", 0.8000015, (60, 10, 80, 30))
        tied = [head("helmet", 0.8000007), head("no_helmet", 0.8)]
        for order in itertools.permutations([unrelated, *tied]):
            self.assertEqual(select_head_detections(order), [unrelated])

    def test_weaker_duplicate_cannot_revive_an_abstained_head(self):
        tied = [head(), head("no_helmet"), head("helmet", 0.7)]
        for order in itertools.permutations(tied):
            self.assertEqual(select_head_detections(order), [])

    def test_optional_ambiguous_observation_is_a_copy_with_original_evidence(self):
        helmet, no_helmet = head(), head("no_helmet")
        for order in itertools.permutations([helmet, no_helmet]):
            found = select_head_detections(order, include_ambiguous=True)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].label, "helmet_uncertain")
            self.assertEqual(found[0].category, "helmet_uncertain")
            self.assertEqual(found[0].box, helmet.box)
            self.assertEqual(found[0].confidence, helmet.confidence)
            self.assertIsNot(found[0], helmet)
            self.assertIsNot(found[0], no_helmet)
        self.assertEqual((helmet.label, no_helmet.label), ("helmet", "no_helmet"))

    def test_ambiguous_marker_suppresses_weaker_duplicate(self):
        found = select_head_detections([head(), head("no_helmet"), head(confidence=0.6)],
                                       include_ambiguous=True)
        self.assertEqual([item.label for item in found], ["helmet_uncertain"])

    def test_separate_tied_heads_get_separate_ambiguous_observations(self):
        detections = [head(label, box=box)
                      for box in ((0, 0, 20, 20), (60, 0, 80, 20))
                      for label in ("helmet", "no_helmet")]
        found = select_head_detections(detections, include_ambiguous=True)
        self.assertEqual(len(found), 2)
        self.assertEqual({item.box for item in found}, {(0, 0, 20, 20), (60, 0, 80, 20)})
        self.assertTrue(all(item.label == "helmet_uncertain" for item in found))

    def test_bridging_tied_box_does_not_transitively_merge_distinct_heads(self):
        detections = [head("helmet", box=(0, 0, 20, 20)),
                      head("no_helmet", box=(4, 0, 24, 20)),
                      head("helmet", box=(8, 0, 28, 20))]
        for order in itertools.permutations(detections):
            found = select_head_detections(order, include_ambiguous=True)
            self.assertEqual(len(found), 2)
            self.assertEqual({item.box for item in found}, {(0, 0, 20, 20), (8, 0, 28, 20)})

    def test_same_label_tie_uses_deterministic_box_order(self):
        first, second = head(box=(10, 10, 30, 30)), head(box=(11, 11, 31, 31))
        for order in itertools.permutations([first, second]):
            self.assertEqual(select_head_detections(order), [first])

    def test_nested_predictions_cast_only_one_observation(self):
        stronger = head("helmet", 0.9, (0, 0, 40, 40))
        weaker = head("no_helmet", 0.8, (15, 15, 25, 25))
        self.assertEqual(select_head_detections([weaker, stronger]), [stronger])

    def test_separate_head_survives_an_ambiguous_group(self):
        separate = head("no_helmet", 0.7, (60, 10, 80, 30))
        self.assertEqual(select_head_detections([head(), separate, head("no_helmet")]), [separate])

    def test_stronger_head_suppresses_one_side_of_a_lower_score_conflict(self):
        stronger = head("helmet", 0.9, (0, 0, 20, 20))
        duplicate = head("no_helmet", 0.8, (4, 0, 24, 20))
        separate = head("helmet", 0.8, (8, 0, 28, 20))
        # The strongest prediction removes the middle box before its weaker
        # tie with the separate head could create a false ambiguity.
        for order in itertools.permutations([stronger, duplicate, separate]):
            self.assertEqual(select_head_detections(order), [stronger, separate])

    def test_empty_input(self):
        self.assertEqual(select_head_detections([]), [])


if __name__ == "__main__":
    unittest.main()
