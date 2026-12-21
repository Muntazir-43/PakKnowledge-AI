import unittest
from unittest.mock import patch

import graph


class TestGraphWorkflow(unittest.TestCase):
    def test_compiled_graph_reused_and_no_cross_session_state_leakage(self):
        self.assertIsNotNone(graph.pakknowledge_graph)
        first_ref = graph.pakknowledge_graph
        self.assertIs(graph.pakknowledge_graph, first_ref)

        with patch.object(graph, "generate_text", return_value="OUT_OF_SCOPE"):
            out1 = graph.ask_question("What is the capital of France?")
            out2 = graph.ask_question("Hello")

        self.assertIn("Pakistan-related", out1["answer"])
        self.assertIn("Hello!", out2["answer"])
        self.assertEqual(out1.get("sources"), [])
        self.assertEqual(out2.get("sources"), [])

    def test_explicit_pakistan_question_skips_classifier_llm_call(self):
        mock_passages = [
            {
                "text": "Pakistan gained independence on 14 August 1947 after the partition of British India.",
                "source": "D:/PakKnowledgeAI/data/documents/History.pdf",
                "title": "History.pdf",
                "category": "History",
                "page": 5,
                "chunk_index": 0,
                "distance": 0.2,
            }
        ]
        llm_responses = [
            '{"sufficient": true, "reason": "Explicitly states date.", "supported_source_ids": ["S1"]}',
            "Pakistan gained independence on 14 August 1947. [S1]",
        ]

        with (
            patch.object(graph, "search_documents", return_value=mock_passages),
            patch.object(graph, "generate_text", side_effect=llm_responses) as mock_llm,
        ):
            result = graph.ask_question("When did Pakistan gain independence?")

        # Only 2 LLM calls: verify + answer (classify was fast-pathed)
        self.assertEqual(mock_llm.call_count, 2)
        self.assertTrue(result["evidence_sufficient"])
        self.assertIn("[S1]", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["id"], "S1")

    def test_out_of_scope_rejection_calls_classifier_only(self):
        with (
            patch.object(graph, "search_documents") as mock_search,
            patch.object(graph, "generate_text", return_value="OUT_OF_SCOPE") as mock_llm,
        ):
            result = graph.ask_question("What is the capital of France?")

        self.assertEqual(mock_llm.call_count, 1)
        mock_search.assert_not_called()
        self.assertIn("Pakistan-related knowledge", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_insufficient_evidence_abstains_without_answer_generation(self):
        mock_passages = [
            {
                "text": "Balochistan is the largest province of Pakistan by land area.",
                "source": "D:/PakKnowledgeAI/data/documents/Geo.pdf",
                "title": "Geo.pdf",
                "category": "Geography",
                "page": 2,
                "chunk_index": 0,
                "distance": 0.4,
            }
        ]
        with (
            patch.object(graph, "search_documents", return_value=mock_passages),
            patch.object(
                graph,
                "generate_text",
                return_value='{"sufficient": false, "reason": "No 1953 GDP figure.", "supported_source_ids": []}',
            ) as mock_llm,
        ):
            result = graph.ask_question("What was the exact GDP of Balochistan in 1953 in Pakistani rupees?")

        # Only 1 LLM call: verify (classify fast-pathed, answer skipped)
        self.assertEqual(mock_llm.call_count, 1)
        self.assertFalse(result["evidence_sufficient"])
        self.assertEqual(result["answer"], graph.ABSTENTION_MESSAGE)
        self.assertEqual(result["sources"], [])

    def test_build_evidence_text_excludes_local_source_path(self):
        passages = [
            {
                "id": "S1",
                "title": "Tourism.pdf",
                "category": "Tourism",
                "page": 9,
                "source": "D:\\Secret\\Path\\Tourism.pdf",
                "text": "Islamabad is a major tourist gateway.",
            }
        ]
        evidence = graph.build_evidence_text(passages)
        self.assertNotIn("D:\\Secret\\Path", evidence)
        self.assertNotIn("Source path or URL", evidence)
        self.assertIn("Islamabad is a major tourist gateway.", evidence)

    def test_unrelated_request_mentioning_pakistan_abstains_safely(self):
        mock_passages = [
            {
                "text": "Pakistan is located in South Asia and bordered by India, Afghanistan, Iran, and China.",
                "source": "geo.pdf",
                "title": "Geo.pdf",
                "category": "Geography",
                "page": 5,
                "chunk_index": 0,
                "distance": 0.4,
            }
        ]
        with (
            patch.object(graph, "search_documents", return_value=mock_passages),
            patch.object(
                graph,
                "generate_text",
                return_value='{"sufficient": false, "reason": "Passages do not provide Python code.", "supported_source_ids": []}',
            ) as mock_llm,
        ):
            result = graph.ask_question("Write a Python program that prints Pakistan.")

        self.assertEqual(mock_llm.call_count, 1)
        self.assertFalse(result["evidence_sufficient"])
        self.assertEqual(result["answer"], graph.ABSTENTION_MESSAGE)

    def test_pakistan_question_without_literal_word_uses_classifier_and_answers(self):
        mock_passages = [
            {
                "text": "Major attractions in Gilgit-Baltistan include Lamsa Rock Carvings in Shigar and Manthal Buddha Rocks in Skardu.",
                "source": "ptdc.pdf",
                "title": "PTDC.pdf",
                "category": "Tourism",
                "page": 62,
                "chunk_index": 0,
                "distance": 0.25,
            }
        ]
        llm_responses = [
            "IN_SCOPE",
            '{"sufficient": true, "reason": "Lists Gilgit-Baltistan attractions.", "supported_source_ids": ["S1"]}',
            "Main tourist attractions in Gilgit-Baltistan include Lamsa Rock Carvings and Manthal Buddha Rocks. [S1]",
        ]
        with (
            patch.object(graph, "search_documents", return_value=mock_passages),
            patch.object(graph, "generate_text", side_effect=llm_responses) as mock_llm,
        ):
            result = graph.ask_question("What are the main tourist attractions in Gilgit-Baltistan?")

        self.assertEqual(mock_llm.call_count, 3)
        self.assertTrue(result["evidence_sufficient"])
        self.assertIn("[S1]", result["answer"])
        self.assertEqual(len(result["sources"]), 1)


if __name__ == "__main__":
    unittest.main()
