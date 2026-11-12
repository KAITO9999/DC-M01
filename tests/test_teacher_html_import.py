import tempfile
import unittest
from pathlib import Path

from src.ai.native.teacher_data import TeacherDataset


class TeacherHtmlImportTests(unittest.TestCase):
    def test_html_import_creates_unapproved_candidates_with_provenance(self):
        html = """<!doctype html><html><head>
        <meta name='dc-m-teacher-id' content='teacher-a'>
        <meta name='dc-m-model-version' content='model-7'>
        <meta name='dc-m-source' content='licensed:dataset-a'>
        </head><body><article data-dc-m-task-id='task-1'>
        <div data-dc-m-role='prompt'>What is <b>2 + 2</b>?</div>
        <div data-dc-m-role='answer'>4</div>
        </article></body></html>"""
        with tempfile.TemporaryDirectory() as directory:
            dataset = TeacherDataset(Path(directory) / "teacher.jsonl")
            result = dataset.import_html(html, filename="examples.html")
            self.assertEqual(result["imported"], 1)
            rows = dataset.list()
            self.assertEqual(rows[0]["prompt"], "What is 2 + 2?")
            self.assertEqual(rows[0]["answer"], "4")
            self.assertEqual(rows[0]["provenance"]["teacher_id"], "teacher-a")
            self.assertEqual(rows[0]["provenance"]["source"], "licensed:dataset-a")
            self.assertEqual(rows[0]["status"], "candidate")
            self.assertEqual(rows[0]["validation"]["status"], "pending")
            self.assertEqual(dataset.approved_training_pairs(), [])

    def test_html_import_ignores_script_style_and_duplicate_rows(self):
        html = """<meta name='dc-m-teacher-id' content='teacher-a'>
        <meta name='dc-m-model-version' content='model-7'>
        <meta name='dc-m-source' content='source-a'>
        <script>do not import this prompt or answer</script>
        <article data-dc-m-task-id='task-1' data-dc-m-prompt='safe prompt' data-dc-m-answer='safe answer'></article>
        <style>.bad { content: 'ignore'; }</style>"""
        with tempfile.TemporaryDirectory() as directory:
            dataset = TeacherDataset(Path(directory) / "teacher.jsonl")
            first = dataset.import_html(html)
            second = dataset.import_html(html)
            self.assertEqual(first["imported"], 1)
            self.assertEqual(second["imported"], 0)
            self.assertEqual(second["duplicates"], 1)
            self.assertEqual(len(dataset.list()), 1)
            self.assertNotIn("do not import", dataset.list()[0]["prompt"])

    def test_html_import_validates_whole_batch_before_any_persisted_write(self):
        html = """<meta name='dc-m-teacher-id' content='teacher-a'>
        <meta name='dc-m-model-version' content='model-7'>
        <meta name='dc-m-source' content='source-a'>
        <article data-dc-m-task-id='valid' data-dc-m-prompt='safe prompt' data-dc-m-answer='safe answer'></article>
        <article data-dc-m-task-id='invalid' data-dc-m-prompt='missing answer'></article>"""
        with tempfile.TemporaryDirectory() as directory:
            dataset = TeacherDataset(Path(directory) / "teacher.jsonl")
            with self.assertRaisesRegex(ValueError, "answer must be a non-empty string"):
                dataset.import_html(html)
            self.assertEqual(dataset.list(), [])

    def test_html_import_requires_provenance_and_bounded_candidate_markup(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = TeacherDataset(Path(directory) / "teacher.jsonl")
            with self.assertRaisesRegex(ValueError, "dc-m-teacher-id"):
                dataset.import_html("<article data-dc-m-task-id='x' data-dc-m-prompt='p' data-dc-m-answer='a'></article>")
            with self.assertRaisesRegex(ValueError, "1 MiB"):
                dataset.import_html("x" * (1024 * 1024 + 1))


if __name__ == "__main__":
    unittest.main()
