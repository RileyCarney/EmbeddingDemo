import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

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

    def test_find_similar_embeddings_invalid_n(self):
        dummy_vector = [0.0] * Embedding.dimensions
        with self.assertRaises(ValueError):
            Embedding.find_similar_embeddings(dummy_vector, n=0)
        with self.assertRaises(ValueError):
            Embedding.find_similar_embeddings(dummy_vector, n=-1)
        with self.assertRaises(ValueError):
            Embedding.find_similar_embeddings(dummy_vector, n=Embedding.vocab_size + 1)

    def test_find_similar_embeddings_with_grad_tensor(self):
        target = torch.zeros(Embedding.dimensions, requires_grad=True)
        results = Embedding.find_similar_embeddings(target, n=2)
        self.assertEqual(len(results), 2)

    def test_load_embeddings_migrates_legacy_pth_atomically(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            old_cwd = os.getcwd()
            os.chdir(tmp_dir)
            try:
                expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
                torch.save({"weight": expected}, "embeddings_qwen.pth")
                out_path = os.path.join(tmp_dir, "migrated.safetensors")

                loaded = Embedding.load_embeddings(out_path)
                self.assertTrue(os.path.exists(out_path))
                self.assertFalse(os.path.exists(out_path + ".tmp"))
                self.assertTrue(torch.equal(loaded, expected))
            finally:
                os.chdir(old_cwd)

    def test_get_model_rejects_wrong_dimensions(self):
        bad_weights = torch.zeros((4, 4))
        with mock.patch.object(Embedding, "_model", None), mock.patch.object(
            Embedding, "load_embeddings", return_value=bad_weights
        ):
            with self.assertRaises(ValueError):
                Embedding.get_model()

    def test_cli_query_and_top_k(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = Embedding.main(["--query", "test query", "--top-k", "3", "--token-index", "1"])

        output = stdout.getvalue()
        self.assertEqual(exit_code, 0)
        self.assertIn("Tokens & IDs:", output)
        self.assertIn("Embeddings shape:", output)
        self.assertIn("Most similar tokens to token 1", output)
        result_lines = [line for line in output.splitlines() if line.startswith("  ")]
        self.assertEqual(len(result_lines), 3)

    def test_cli_invalid_top_k(self):
        for bad_k in ("0", "-3"):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
                Embedding.main(["--top-k", bad_k])
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("--top-k", stderr.getvalue())

    def test_cli_invalid_token_index(self):
        # Negative index fails fast before tokenization
        stderr_neg = io.StringIO()
        with contextlib.redirect_stderr(stderr_neg), self.assertRaises(SystemExit) as ctx_neg:
            Embedding.main(["--query", "HTML", "--token-index", "-1"])
        self.assertEqual(ctx_neg.exception.code, 2)
        self.assertIn("--token-index", stderr_neg.getvalue())

        # Out-of-bounds positive index fails cleanly with range info
        stderr_oob = io.StringIO()
        with contextlib.redirect_stderr(stderr_oob), self.assertRaises(SystemExit) as ctx_oob:
            Embedding.main(["--query", "HTML", "--token-index", "999"])
        self.assertEqual(ctx_oob.exception.code, 2)
        self.assertIn("out of range", stderr_oob.getvalue())

    def test_cli_empty_query(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            Embedding.main(["--query", ""])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("no tokens", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
