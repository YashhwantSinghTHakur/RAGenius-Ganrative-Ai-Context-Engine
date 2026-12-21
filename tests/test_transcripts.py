import ast
import json
import unittest
from pathlib import Path


class TranscriptInputs(unittest.TestCase):
    def test_chunks(self):
        files = list(Path("data/jsons").glob("*.json"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(path=path):
                chunks = json.loads(path.read_text(encoding="utf-8"))["chunks"]
                self.assertTrue(chunks)
                for chunk in chunks:
                    self.assertTrue(chunk["text"].strip())
                    self.assertLessEqual(float(chunk["start"]), float(chunk["end"]))
                    self.assertIn("title", chunk)
                    self.assertIn("number", chunk)

    def test_python_syntax(self):
        for path in Path("backend").glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
