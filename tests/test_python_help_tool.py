import unittest

from src.foundations.execution.python_help import read_python_help


class PythonHelpToolTests(unittest.TestCase):
    def test_reads_real_standard_library_api_docs_without_executing_code(self):
        result = read_python_help("json", symbol="dumps")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["module"], "json")
        self.assertEqual(result["symbol"], "dumps")
        self.assertTrue(result["read_only"])
        self.assertFalse(result["code_execution_performed"])
        self.assertFalse(result["user_code_execution_performed"])
        self.assertTrue(result["module_import_performed"])
        self.assertFalse(result["examples_executed"])
        self.assertIn("dump", result["help"])
        self.assertGreater(result["help_chars"], 0)

    def test_can_read_nested_standard_library_class_method(self):
        result = read_python_help("pathlib", symbol="Path.read_text")
        self.assertIn("read_text", result["help"])
        self.assertTrue(result["read_only"])

    def test_rejects_non_standard_library_and_private_symbols(self):
        for module, symbol in (("torch", None), ("os", "_exit"), ("json", "__dict__"), ("antigravity", None)):
            with self.subTest(module=module, symbol=symbol), self.assertRaises(ValueError):
                read_python_help(module, symbol=symbol)

    def test_help_output_is_bounded(self):
        result = read_python_help("sys", max_chars=128)
        self.assertLessEqual(len(result["help"]), 128)
        self.assertTrue(result["truncated"])

    def test_rejects_module_names_with_path_or_code_syntax(self):
        for module in ("../json", "json;os", "json.__dict__"):
            with self.subTest(module=module), self.assertRaises(ValueError):
                read_python_help(module)


if __name__ == "__main__":
    unittest.main()
