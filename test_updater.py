import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from updater import Release, download_verified


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.data = b"x" * (2 * 1024**2 + 37)
        self.release = Release("v1.2.3", "", len(self.data), hashlib.sha256(self.data).hexdigest())

    def download(self, data, callback):
        with patch("updater.urllib.request.urlopen", return_value=io.BytesIO(data)):
            return download_verified(self.release, self.directory, callback)

    def test_progress_counts_written_bytes_including_partial_chunk(self):
        received = []
        staged = self.download(self.data, received.append)
        self.assertEqual(received, [1024**2, 2 * 1024**2, len(self.data)])
        self.assertEqual(staged.read_bytes(), self.data)

    def test_invalid_downloads_are_discarded(self):
        for data in (self.data[:-1], self.data + b"x", b"y" + self.data[1:]):
            received = []
            with self.assertRaises(ValueError):
                self.download(data, received.append)
            self.assertTrue(all(size <= self.release.size for size in received))
            self.assertEqual(list(self.directory.iterdir()), [])

    def test_interrupted_progress_discards_partial_file(self):
        class Interrupted(BaseException):
            pass

        def interrupt(received):
            raise Interrupted

        with self.assertRaises(Interrupted):
            self.download(self.data, interrupt)
        self.assertEqual(list(self.directory.iterdir()), [])
