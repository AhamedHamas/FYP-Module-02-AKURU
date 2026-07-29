from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from backend.pipeline import ASSET_ROOT, clean_scriptio_input, get_top3_results


ROOT = Path(__file__).resolve().parents[1]
NOISY_INPUT = "යටිකංඉදිමීඋගුරරෙදෙ නෙන් ලැයඉවිමීකරවලපුගර නෙන්"
MALFORMED_INPUT = "යටිකංඉදිමීඋගුරරෙදෙ නෙන් ලැයඉවිමීිකරවලපුගර නෙන්"
EXPECTED_SENTENCE = "යටිකං ඉදිමී උගුර රෙදෙ නෙන් ලැය ඉදිමී කරමල පැරෙ නෙන්"


class AssetTests(unittest.TestCase):
    def test_default_asset_root_is_packaged_directory(self) -> None:
        self.assertEqual(ASSET_ROOT, (ROOT / "assets").resolve())

    def test_manifest_files_exist_and_match_size_and_checksum(self) -> None:
        manifest = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["assets"]), 9)
        for item in manifest["assets"]:
            with self.subTest(path=item["path"]):
                path = ROOT / "assets" / item["path"]
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_size, item["size_bytes"])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(digest, item["sha256"])

    def test_missing_asset_root_reports_expected_filename(self) -> None:
        environment = os.environ.copy()
        environment["AKURU_ASSET_ROOT"] = str(ROOT / "does-not-exist")
        result = subprocess.run(
            [sys.executable, "-c", "import backend.pipeline"],
            cwd=ROOT,
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("bilstm/bilstm_grapheme_best.pt", result.stderr)
        self.assertIn("AKURU_ASSET_ROOT", result.stderr)


class PipelineRegressionTests(unittest.TestCase):
    def test_conflicting_vowel_sign_is_removed(self) -> None:
        self.assertEqual(
            clean_scriptio_input(MALFORMED_INPUT),
            clean_scriptio_input(NOISY_INPUT),
        )

    def test_contextual_error_correction_recovers_expected_sentence(self) -> None:
        self.assertEqual(
            get_top3_results(MALFORMED_INPUT)[0]["sentence"],
            EXPECTED_SENTENCE,
        )

    def test_short_input_is_not_replaced_by_unrelated_frequent_bigram(self) -> None:
        self.assertEqual(
            get_top3_results("වතුරබොන්න")[0]["sentence"],
            "වතුර බොන්න",
        )


if __name__ == "__main__":
    unittest.main()
