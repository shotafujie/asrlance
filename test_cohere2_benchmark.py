import sys
import unittest

import batch_benchmark as bb
from fileRecognizer import get_model_info


class Cohere2Aliases(unittest.TestCase):
    EXPECTED = {
        "cohere2": ("CohereLabs/cohere-transcribe-2.0", "verbatim"),
        "cohere2-clean": ("CohereLabs/cohere-transcribe-2.0", "clean"),
        "cohere2nano": ("CohereLabs/cohere-transcribe-2.0-nano", "verbatim"),
        "cohere2nano-clean": ("CohereLabs/cohere-transcribe-2.0-nano", "clean"),
    }

    def test_configs_map_to_official_repo_and_mode(self):
        self.assertEqual(bb.COHERE2_CONFIGS, self.EXPECTED)

    def test_aliases_are_registered_runners_with_model_info(self):
        for alias, (model_id, mode) in self.EXPECTED.items():
            self.assertIn(alias, bb.RUNNERS)
            info = get_model_info(alias)
            self.assertEqual(info["alias"], alias)
            self.assertIn(model_id.split("/")[1], info["name"])
            self.assertIn(mode, info["name"])

    def test_old_cohere_alias_untouched(self):
        self.assertIs(bb.RUNNERS["cohere"], bb.build_cohere_runner)

    def test_registration_does_not_load_model_libraries(self):
        self.assertNotIn("transformers", sys.modules)


if __name__ == "__main__":
    unittest.main()
