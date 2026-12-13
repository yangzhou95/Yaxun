"""Offline regression checks for pinned downloads and verify-only mode."""
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_data as dd
import download_lexicons as dl


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lexicon_zip(value="0.1"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt",
                   f"term\tvalence\tarousal\tdominance\nexample\t{value}\t0.2\t0.3\n")
    return buf.getvalue()


class DownloadIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_dataset_mismatch_does_not_replace_or_extract(self):
        path = self.root / "sample.zip"
        path.write_bytes(b"previous local copy")
        spec = {"sample": [(path.name, "https://example.invalid/data.zip", "0" * 64, True)]}
        with patch.dict(dd.FILES, spec), patch.object(dd.urllib.request, "urlopen", return_value=io.BytesIO(lexicon_zip())), patch.object(dd, "unzip") as unzip:
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                dd.download("sample", self.root, set())
        self.assertEqual(path.read_bytes(), b"previous local copy")
        self.assertFalse(path.with_suffix(".zip.part").exists())
        unzip.assert_not_called()

    def test_valid_dataset_download_is_reused_without_network(self):
        payload = b"id,value\n1,2\n"
        spec = {"sample": [("sample.csv", "https://example.invalid/data.csv", digest(payload), False)]}
        with patch.dict(dd.FILES, spec), patch.object(dd.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as net:
            dd.download("sample", self.root, set())
            dd.download("sample", self.root, set())
        net.assert_called_once()
        self.assertEqual((self.root / "sample.csv").read_bytes(), payload)

    def test_verify_only_rejects_changed_values_with_valid_shape(self):
        path = self.root / "sample.csv"
        path.write_bytes(b"id,value\n1,999\n")
        spec = {"sample": [(path.name, "https://example.invalid/data.csv", digest(b"id,value\n1,2\n"), False)]}
        with patch.dict(dd.FILES, spec), patch.dict(dd.CHECKS, {"sample": lambda *_: [("rows", 1, 1)]}), patch.object(sys, "argv", ["download_data.py", "--only", "sample", "--verify-only", "--data-dir", str(self.root)]), patch.object(dd.urllib.request, "urlopen") as net:
            with self.assertRaises(SystemExit) as cm:
                dd.main()
        self.assertNotEqual(cm.exception.code, 0)
        net.assert_not_called()

    def test_verify_only_valid_file_and_skipped_audio(self):
        payload = b"id,value\n1,2\n"
        (self.root / "sample.csv").write_bytes(payload)
        spec = {"sample": [("sample.csv", "unused", digest(payload), False), (dd.EMOTIFY_AUDIO, "unused", "0" * 64, True)]}
        with patch.dict(dd.FILES, spec), patch.dict(dd.CHECKS, {"sample": lambda *_: [("rows", 1, 1)]}), patch.object(sys, "argv", ["download_data.py", "--only", "sample", "--verify-only", "--no-audio", "--data-dir", str(self.root)]), patch.object(dd.urllib.request, "urlopen") as net:
            dd.main()
        net.assert_not_called()

    def test_verify_rejects_edited_extracted_values_despite_intact_archive(self):
        payload = lexicon_zip("0.1")
        archive = self.root / "sample.zip"
        archive.write_bytes(payload)
        with zipfile.ZipFile(archive) as z:
            z.extractall(self.root)
        extracted = self.root / "NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"
        extracted.write_text(extracted.read_text().replace("0.1", "0.9"))
        spec = {"sample": [(archive.name, "unused", digest(payload), True)]}
        with patch.dict(dd.FILES, spec), patch.dict(dd.CHECKS, {"sample": lambda *_: [("rows", 1, 1)]}):
            self.assertFalse(dd.verify("sample", self.root, set()))
        self.assertEqual(archive.read_bytes(), payload)
        self.assertIn("0.9", extracted.read_text())  # verification must not repair or overwrite

    def test_verify_archive_members_present_missing_and_source_missing(self):
        payload = lexicon_zip()
        archive = self.root / "sample.zip"
        archive.write_bytes(payload)
        with zipfile.ZipFile(archive) as z:
            z.extractall(self.root)
        extracted = self.root / "NRC-VAD-Lexicon-v2.1/NRC-VAD-Lexicon-v2.1.txt"
        spec = {"sample": [(archive.name, "unused", digest(payload), True)]}
        with patch.dict(dd.FILES, spec), patch.dict(dd.CHECKS, {"sample": lambda *_: [("rows", 1, 1)]}):
            self.assertTrue(dd.verify("sample", self.root, set()))
            extracted.unlink()
            self.assertFalse(dd.verify("sample", self.root, set()))
            archive.unlink()
            self.assertFalse(dd.verify("sample", self.root, set()))

    def test_lexicon_mismatch_never_extracts_changed_scores(self):
        archive = self.root / "lexicons/nrc_vad/NRC-VAD-Lexicon-v2.1.zip"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"previous local copy")
        with patch.object(dl, "SHA256", digest(lexicon_zip("0.1"))), patch.object(dl, "N_TERMS", 1), patch.object(dl.urllib.request, "urlopen", return_value=io.BytesIO(lexicon_zip("0.9"))), patch.object(sys, "argv", ["download_lexicons.py", "--data-dir", str(self.root)]):
            with self.assertRaises(SystemExit) as cm:
                dl.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertEqual(archive.read_bytes(), b"previous local copy")
        self.assertFalse(archive.with_suffix(".zip.part").exists())
        self.assertFalse((archive.parent / "NRC-VAD-Lexicon-v2.1").exists())

    def test_valid_lexicon_download_succeeds_and_is_reused(self):
        payload = lexicon_zip()
        with patch.object(dl, "SHA256", digest(payload)), patch.object(dl, "N_TERMS", 1), patch.object(dl.urllib.request, "urlopen", return_value=io.BytesIO(payload)) as net, patch.object(sys, "argv", ["download_lexicons.py", "--data-dir", str(self.root)]):
            for _ in range(2):
                with self.assertRaises(SystemExit) as cm:
                    dl.main()
                self.assertEqual(cm.exception.code, 0)
        net.assert_called_once()


if __name__ == "__main__":
    unittest.main()
