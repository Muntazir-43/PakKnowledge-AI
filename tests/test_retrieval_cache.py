from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import retrieval.search as search_mod


class TestChromaResourceCaching(unittest.TestCase):
    def setUp(self):
        search_mod._load_chroma_collection.cache_clear()

    def tearDown(self):
        search_mod._load_chroma_collection.cache_clear()

    def test_reuses_cached_collection_across_queries(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 1
        mock_collection.query.return_value = {
            "documents": [[
                "Pakistan gained independence on 14 August 1947 following the end of British colonial rule in South Asia."
            ]],
            "metadatas": [[{"source": "doc.pdf", "title": "History", "page": 1}]],
            "distances": [[0.1]],
        }
        mock_client = MagicMock()
        mock_client.get_collection.return_value = mock_collection

        with (
            patch.object(search_mod, "CHROMA_DIR", Path("d:/PakKnowledgeAI/data/chroma_db")),
            patch.object(Path, "exists", return_value=True),
            patch.object(search_mod.chromadb, "PersistentClient", return_value=mock_client) as mock_client_cls,
        ):
            res1 = search_mod.search_documents("independence of Pakistan", top_k=5)
            res2 = search_mod.search_documents("capital of Pakistan", top_k=5)

        self.assertEqual(len(res1), 1)
        self.assertEqual(len(res2), 1)
        self.assertEqual(mock_client_cls.call_count, 1)
        self.assertEqual(mock_client.get_collection.call_count, 1)
        mock_client.get_or_create_collection.assert_not_called()

    def test_missing_chroma_dir_raises_without_creating_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_dir = Path(tmpdir) / "missing_chroma_db"
            with (
                patch.object(search_mod, "CHROMA_DIR", missing_dir),
                patch.object(search_mod.chromadb, "PersistentClient") as mock_client_cls,
            ):
                with self.assertRaises(FileNotFoundError):
                    search_mod.get_chroma_collection()

            self.assertFalse(missing_dir.exists())
            mock_client_cls.assert_not_called()

    def test_missing_collection_does_not_create_empty_collection(self):
        mock_client = MagicMock()
        mock_client.get_collection.side_effect = ValueError("Collection not found")

        with (
            patch.object(search_mod, "CHROMA_DIR", Path("d:/PakKnowledgeAI/data/chroma_db")),
            patch.object(Path, "exists", return_value=True),
            patch.object(search_mod.chromadb, "PersistentClient", return_value=mock_client),
        ):
            with self.assertRaises(ValueError):
                search_mod.get_chroma_collection()

        mock_client.get_or_create_collection.assert_not_called()

    def test_concurrent_sessions_initialize_once(self):
        mock_collection = MagicMock()
        mock_client = MagicMock()
        mock_client.get_collection.return_value = mock_collection

        with (
            patch.object(search_mod, "CHROMA_DIR", Path("d:/PakKnowledgeAI/data/chroma_db")),
            patch.object(Path, "exists", return_value=True),
            patch.object(search_mod.chromadb, "PersistentClient", return_value=mock_client) as mock_client_cls,
        ):
            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(lambda _: search_mod.get_chroma_collection(), range(12)))

        self.assertEqual(mock_client_cls.call_count, 1)
        self.assertEqual(mock_client.get_collection.call_count, 1)
        self.assertTrue(all(item is mock_collection for item in results))

    def test_is_low_value_page_filters_boilerplate_and_contact_only(self):
        cover = "An Initiative of the Government of Pakistan\nPakistan Tourism Development Corporation\nwww.tourism.gov.pk"
        contact = "Kohsar Block (Ground Floor), Pak Secretariat, Islamabad.\nwww.tourism.gov.pk\nPakistan Tourism Development Corporation\n(+92) 51 9212827 (+92) 51 9212853"
        impressum = "62 Tourism in Pakistan\nImpressum\nPhoto Credits\nProduced by: PTDC\nwww.tourism.gov.pk\nAll Copyrights are reserved by Pakistan Tourism Development Corporation."
        disclaimer = "This Guide contains information from sources believed to be trustworthy including websites, web portals and publications of public and private sector. It is not guaranteed for accuracy."
        map_label = "Map of Punjab 19 Tourism in Pakistan"

        self.assertTrue(search_mod.is_low_value_page(cover))
        self.assertTrue(search_mod.is_low_value_page(contact))
        self.assertTrue(search_mod.is_low_value_page(impressum))
        self.assertTrue(search_mod.is_low_value_page(disclaimer))
        self.assertTrue(search_mod.is_low_value_page(map_label))

    def test_is_low_value_page_preserves_factual_passages_even_with_url(self):
        factual = (
            "Islamabad, the capital city of Pakistan, is ranked as one of the most beautiful "
            "cities in the world. It serves as the gateway tourist destination for visitors "
            "traveling to the northern mountains, and official tourism updates are published "
            "at www.tourism.gov.pk for domestic and international travelers."
        )
        self.assertFalse(search_mod.is_low_value_page(factual))

    def test_search_preserves_ranking_and_source_metadata(self):
        mock_collection = MagicMock()
        mock_collection.count.return_value = 3
        mock_collection.query.return_value = {
            "documents": [[
                "Kohsar Block (Ground Floor), Pak Secretariat, Islamabad. www.tourism.gov.pk (+92) 51 9212827",
                "Islamabad is the capital city of Pakistan and serves as the gateway for northern mountain tourism.",
                "Karachi is the largest city in Pakistan and the capital of Sindh province on the Arabian Sea coast.",
            ]],
            "metadatas": [[
                {"source": "ptdc.pdf", "title": "PTDC.pdf", "category": "Tourism", "page": 66, "chunk_index": 0},
                {"source": "ptdc.pdf", "title": "PTDC.pdf", "category": "Tourism", "page": 9, "chunk_index": 0},
                {"source": "ptdc.pdf", "title": "PTDC.pdf", "category": "Tourism", "page": 26, "chunk_index": 0},
            ]],
            "distances": [[0.20, 0.30, 0.40]],
        }
        mock_client = MagicMock()
        mock_client.get_collection.return_value = mock_collection

        with (
            patch.object(search_mod, "CHROMA_DIR", Path("d:/PakKnowledgeAI/data/chroma_db")),
            patch.object(Path, "exists", return_value=True),
            patch.object(search_mod.chromadb, "PersistentClient", return_value=mock_client),
        ):
            results = search_mod.search_documents("tourist destinations", top_k=5)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["page"], 9)
        self.assertEqual(results[1]["page"], 26)
        self.assertLess(results[0]["distance"], results[1]["distance"])
        self.assertEqual(results[0]["title"], "PTDC.pdf")
        self.assertEqual(results[0]["category"], "Tourism")


if __name__ == "__main__":
    unittest.main()
