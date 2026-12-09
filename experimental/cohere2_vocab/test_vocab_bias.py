import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vocab_bias import boost_ids, build_variants, insert_context


class BoostIds(unittest.TestCase):
    V = [[10, 11, 12], [20, 21]]

    def test_first_tokens_always_boosted(self):
        self.assertEqual(boost_ids([], self.V), {10, 20})

    def test_continuation_boosted_only_after_matching_prefix(self):
        self.assertEqual(boost_ids([5, 10], self.V), {10, 20, 11})
        self.assertEqual(boost_ids([10, 11], self.V), {10, 20, 12})

    def test_completed_word_gets_no_extra_boost(self):
        self.assertEqual(boost_ids([20, 21], self.V), {10, 20})

    def test_broken_prefix_not_boosted(self):
        self.assertEqual(boost_ids([10, 99], self.V), {10, 20})


class BuildVariants(unittest.TestCase):
    def test_word_initial_and_mid_sentence_forms_deduplicated(self):
        vocab = {"▁Cl": 1, "aude": 2, "の": 3, "Cl": 4}

        def tok(text):
            if text == "Claude":
                return [1, 2]
            if text == "のClaude":
                return [3, 4, 2]
            if text == "の":
                return [3]
            raise AssertionError(text)

        self.assertEqual(build_variants(tok, ["Claude"]), [[1, 2], [4, 2]])

    def test_mid_sentence_form_skipped_when_prefix_does_not_split_cleanly(self):
        def tok(text):
            return {"X": [1], "のX": [7], "の": [3]}[text]

        self.assertEqual(build_variants(tok, ["X"]), [[1]])

    def test_lone_word_boundary_token_is_stripped_from_head(self):
        def tok(text):
            return {"東京": [9, 5], "の東京": [3, 5], "の": [3]}[text]

        self.assertEqual(build_variants(tok, ["東京"], drop_leading={9}), [[5]])


class InsertContext(unittest.TestCase):
    def test_context_goes_between_startofcontext_and_startoftranscript(self):
        prompt = "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|ja|>"
        self.assertEqual(
            insert_context(prompt, "OpenAI、Claude"),
            "<|startofcontext|>OpenAI、Claude<|startoftranscript|><|pnc|><|verbatim|><|ja|>",
        )

    def test_empty_context_keeps_prompt(self):
        prompt = "<|startofcontext|><|startoftranscript|>"
        self.assertEqual(insert_context(prompt, ""), prompt)


if __name__ == "__main__":
    unittest.main()
