import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import build_prompt, check, detect_script, parse_nli, parse_number

NLI_ITEM = {"task": "nli", "en": {"premise": "p", "hypothesis": "h"},
            "ur": {"premise": "p", "hypothesis": "h"}, "roman": {"premise": "p", "hypothesis": "h"}}
MATH_ITEM = {"task": "math", "en": {"question": "q"}, "ur": {"question": "q"}, "roman": {"question": "q"}}


class TestParseNli(unittest.TestCase):
    def test_single_word(self):
        self.assertEqual(parse_nli("entailment"), 0)
        self.assertEqual(parse_nli("Neutral"), 1)
        self.assertEqual(parse_nli("contradiction"), 2)

    def test_inflections(self):
        self.assertEqual(parse_nli("The hypothesis is entailed."), 0)
        self.assertEqual(parse_nli("This contradicts the premise."), 2)
        self.assertEqual(parse_nli("They are neutrally related."), 1)

    def test_answer_line_wins(self):
        self.assertEqual(parse_nli("At first I thought contradiction.\nAnswer: entailment"), 0)
        self.assertEqual(parse_nli("It could be neutral, but no.\nAnswer: contradiction"), 2)

    def test_last_mention_wins(self):
        self.assertEqual(parse_nli("This is not entailment, it is a contradiction."), 2)

    def test_none(self):
        self.assertIsNone(parse_nli("I cannot tell."))


class TestParseNumber(unittest.TestCase):
    def test_answer_line(self):
        self.assertEqual(parse_number("blah 3 blah\nAnswer: 42"), 42.0)

    def test_last_number_wins(self):
        self.assertEqual(parse_number("2 plus 3 is 5"), 5.0)

    def test_comma_and_negative(self):
        self.assertEqual(parse_number("Answer: -1,250"), -1250.0)

    def test_decimal(self):
        self.assertAlmostEqual(parse_number("Answer: 7.5"), 7.5)

    def test_none(self):
        self.assertIsNone(parse_number("no digits here"))


class TestCheck(unittest.TestCase):
    def test_nli(self):
        self.assertEqual(check(0, 0, "nli"), 1)
        self.assertEqual(check(1, 0, "nli"), 0)
        self.assertEqual(check(None, 0, "nli"), 0)

    def test_math(self):
        self.assertEqual(check(42.0, 42, "math"), 1)
        self.assertEqual(check(42.00001, 42, "math"), 1)
        self.assertEqual(check(None, 42, "math"), 0)


class TestScript(unittest.TestCase):
    def test_latin(self):
        self.assertEqual(detect_script("This is English text."), "latin")

    def test_arabic(self):
        self.assertEqual(detect_script("یہ اردو متن ہے"), "arabic")

    def test_mixed(self):
        self.assertEqual(detect_script("اردو text"), "mixed")

    def test_none(self):
        self.assertEqual(detect_script("12345 !!!"), "none")


class TestPrompt(unittest.TestCase):
    def test_script_content_used(self):
        u = build_prompt(NLI_ITEM, "ur", "direct")
        self.assertIn("Premise: p", u)
        m = build_prompt(MATH_ITEM, "roman", "cot")
        self.assertIn("Problem: q", m)
        self.assertIn("step by step", m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
