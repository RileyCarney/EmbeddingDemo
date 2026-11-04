import unittest
import torch
import Embedding


class TestEmbedding(unittest.TestCase):
    def test_import_and_lazy_initialization(self):
        # Module should import cleanly without pre-initializing large models
        self.assertIsNotNone(Embedding.get_tokenizer())
        self.assertIsNotNone(Embedding.get_model())

    def test_prompt_to_embeddings(self):
        prompt = "test tokenization"
        token_ids, embeddings, token_strs = Embedding.prompt_to_embeddings(prompt)
        self.assertIsInstance(token_ids, list)
        self.assertIsInstance(token_strs, list)
        self.assertEqual(len(token_ids), len(token_strs))
        self.assertEqual(embeddings.dim(), 3)  # [batch_size=1, seq_len, dim=1536]
        self.assertEqual(embeddings.shape[2], Embedding.dimensions)

    def test_find_similar_embeddings_with_tensor_1d_and_2d(self):
        token_ids, embeddings, token_strs = Embedding.prompt_to_embeddings("HTML")
        # 1D tensor [1536]
        target_1d = embeddings[0, 0]
        results_1d = Embedding.find_similar_embeddings(target_1d, n=3)
        self.assertEqual(len(results_1d), 3)
        # The top result for its own embedding should be 'HTML' with similarity near 1.0
        self.assertIn("HTML", results_1d[0][0])
        self.assertAlmostEqual(results_1d[0][1], 1.0, places=3)

        # 2D tensor [1, 1536]
        target_2d = embeddings[0:1, 0]
        results_2d = Embedding.find_similar_embeddings(target_2d, n=3)
        self.assertEqual(len(results_2d), 3)
        self.assertEqual(results_1d[0][0], results_2d[0][0])

    def test_find_similar_embeddings_with_sequence(self):
        # Sequence of floats
        dummy_vector = [0.0] * Embedding.dimensions
        results = Embedding.find_similar_embeddings(dummy_vector, n=2)
        self.assertEqual(len(results), 2)
        self.assertIsInstance(results[0][0], str)
        self.assertIsInstance(results[0][1], float)

    def test_dimension_validation(self):
        invalid_vector = [0.0] * 10
        with self.assertRaises(ValueError):
            Embedding.find_similar_embeddings(invalid_vector)


if __name__ == "__main__":
    unittest.main()
