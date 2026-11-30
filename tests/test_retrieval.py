import unittest
from types import SimpleNamespace
from retrieval import extract_pdf_text, select_chunks

class RetrievalTests(unittest.TestCase):
    def test_empty_pages_are_ignored(self):
        reader = SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: None), SimpleNamespace(extract_text=lambda: "Evidence")])
        self.assertEqual(extract_pdf_text(reader), "Evidence")
    def test_scanned_pdf_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "OCR"):
            extract_pdf_text(SimpleNamespace(pages=[]))
    def test_short_document_does_not_duplicate_last_chunk(self):
        class Index:
            def search(self, embedding, k):
                self.k = k
                return None, [[0, -1, 99]]
        index = Index()
        self.assertEqual(select_chunks(index, None, ["only chunk"]), ["only chunk"])
        self.assertEqual(index.k, 1)
    def test_empty_document_does_not_query_index(self):
        self.assertEqual(select_chunks(None, None, []), [])

if __name__ == "__main__": unittest.main()
