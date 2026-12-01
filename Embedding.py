# Source code used from: https://huggingface.co/spaces/hesamation/primer-llm-embedding

import argparse
import os
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

vocab_size: int = 151936
dimensions: int = 1536
tokenizer_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
# Pinned Hugging Face commit, so upstream changes are not silently downloaded and run.
model_revision: str = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
embeddings_filename: str = "embeddings_qwen.safetensors"
model_name: str = tokenizer_name

_tokenizer: PreTrainedTokenizerBase | None = None
_model: "EmbeddingModel | None" = None


class EmbeddingModel(nn.Module):
    def __init__(self, weights: torch.Tensor) -> None:
        super().__init__()
        self.embedding: nn.Embedding = nn.Embedding.from_pretrained(weights, freeze=True)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.embedding(input_ids))


def extract_embeddings(path: str = embeddings_filename) -> None:
    """Download the pinned model and save its input-embedding state_dict to `path`."""
    pretrained_model: PreTrainedModel = cast(
        PreTrainedModel,
        AutoModel.from_pretrained(
            model_name, revision=model_revision, trust_remote_code=False
        ),
    )
    embeddings_layer: nn.Module = pretrained_model.get_input_embeddings()
    weight: torch.Tensor = cast(nn.Embedding, embeddings_layer).weight.data
    tmp_path = path + ".tmp"
    save_file({"weight": weight}, tmp_path)
    os.replace(tmp_path, path)


def load_embeddings(path: str = embeddings_filename) -> torch.Tensor:
    """Load embedding tensor using zero-copy safetensors, migrating legacy .pth if needed."""
    if os.path.exists(path):
        return load_file(path)["weight"]
    legacy_pth = "embeddings_qwen.pth"
    if os.path.exists(legacy_pth):
        # shortcut: migrate legacy pickle once to safetensors for 600x faster startup
        data: torch.Tensor = cast(
            dict[str, torch.Tensor],
            torch.load(legacy_pth, weights_only=True, map_location="cpu"),
        )["weight"]
        save_file({"weight": data}, path)
        return data
    extract_embeddings(path)
    return load_file(path)["weight"]


def get_tokenizer() -> PreTrainedTokenizerBase:
    """Lazily load and cache the tokenizer."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = cast(
            PreTrainedTokenizerBase,
            AutoTokenizer.from_pretrained(
                tokenizer_name, revision=model_revision, trust_remote_code=False
            ),
        )
    return _tokenizer


def get_model() -> EmbeddingModel:
    """Lazily load and cache the embedding model."""
    global _model
    if _model is None:
        weights = load_embeddings(embeddings_filename)
        if weights.size() != (vocab_size, dimensions):
            raise ValueError(
                f"Loaded embeddings dimensions {tuple(weights.size())} do not match expected ({vocab_size}, {dimensions})."
            )
        _model = EmbeddingModel(weights)
        _model.eval()
    return _model


def _decode_token(tokenizer: PreTrainedTokenizerBase, token_id: int) -> str:
    """Decode a single token ID to a string."""
    decoded = tokenizer.decode(token_id)
    return decoded if isinstance(decoded, str) else decoded[0]


def prompt_to_embeddings(
    prompt: str,
    model: EmbeddingModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> tuple[list[int], torch.Tensor, list[str]]:
    """Convert text prompt into token IDs, embedding tensor, and token strings."""
    tok = tokenizer or get_tokenizer()
    mdl = model or get_model()

    tokens: Any = tok(prompt, return_tensors="pt")
    input_ids: torch.Tensor = cast(torch.Tensor, tokens["input_ids"])
    embeddings: torch.Tensor = mdl(input_ids)
    token_id_list: list[int] = cast(list[int], input_ids[0].tolist())
    token_str: list[str] = [_decode_token(tok, t_id) for t_id in token_id_list]
    return token_id_list, embeddings, token_str


def find_similar_embeddings(
    target_embedding: torch.Tensor | Sequence[float],
    n: int = 10,
    model: EmbeddingModel | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> list[tuple[str, float]]:
    """Find the n most similar token embeddings to target_embedding using cosine similarity."""
    if n < 1:
        raise ValueError(f"Expected n >= 1, got {n}")

    tok = tokenizer or get_tokenizer()
    mdl = model or get_model()
    all_embeddings: torch.Tensor = mdl.embedding.weight

    if isinstance(target_embedding, torch.Tensor):
        target = target_embedding.to(device=all_embeddings.device, dtype=all_embeddings.dtype)
    else:
        target = torch.tensor(target_embedding, dtype=all_embeddings.dtype, device=all_embeddings.device)

    target = target.reshape(-1)
    if target.numel() != dimensions:
        raise ValueError(f"Expected embedding vector of size {dimensions}, got {target.numel()}")

    similarities: torch.Tensor = torch.nn.functional.cosine_similarity(target.unsqueeze(0), all_embeddings)
    top_n_similarities, top_n_indices = torch.topk(similarities, n)

    results: list[tuple[str, float]] = []
    for idx, score in zip(top_n_indices.tolist(), top_n_similarities.tolist()):
        word = _decode_token(tok, idx)
        results.append((word, float(score)))
    return results


def print_tokens_and_embeddings(prompt: str) -> tuple[list[int], torch.Tensor, list[str]]:
    """Print tokens, IDs, and embedding tensor shape for a prompt."""
    token_id_list, embeddings, token_str = prompt_to_embeddings(prompt)
    print(f"Tokens & IDs: {list(zip(token_str, token_id_list))}")
    print(f"Embeddings shape: {embeddings.shape}")
    return token_id_list, embeddings, token_str


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Inspect token embeddings and find nearest vocabulary tokens by cosine similarity."
    )
    parser.add_argument(
        "--query",
        type=str,
        default="HTML coders are not considered programmers",
        help="Input text prompt to tokenize and inspect.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of nearest vocabulary tokens to display (must be >= 1).",
    )
    parser.add_argument(
        "--token-index",
        type=int,
        default=0,
        help="Zero-based index of the prompt token vector to query.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for querying token embeddings."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.top_k < 1:
        parser.error(f"--top-k must be >= 1, got {args.top_k}.")
    if args.top_k > vocab_size:
        parser.error(f"--top-k must be <= {vocab_size}, got {args.top_k}.")
    if args.token_index < 0:
        parser.error(f"--token-index must be >= 0, got {args.token_index}.")

    ids, emb, tokens = prompt_to_embeddings(args.query)
    if not ids:
        parser.error("Query produced no tokens.")
    if not (0 <= args.token_index < len(ids)):
        parser.error(
            f"--token-index {args.token_index} is out of range for prompt with {len(ids)} token(s) "
            f"(valid: 0..{len(ids) - 1})."
        )

    print(f"Tokens & IDs: {list(zip(tokens, ids))}")
    print(f"Embeddings shape: {emb.shape}")
    selected_token = tokens[args.token_index]
    print(f"\nMost similar tokens to token {args.token_index} ({selected_token!r}):")
    for word, score in find_similar_embeddings(emb[0][args.token_index], n=args.top_k):
        print(f"  {word!r}: {score:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
