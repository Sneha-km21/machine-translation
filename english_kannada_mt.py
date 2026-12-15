"""Train and use a small English-to-Kannada attention-based translator."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import sacrebleu
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)


class Vocabulary:
    def __init__(self, tokens: Sequence[str]) -> None:
        self.tokens = list(tokens)
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def build(
        cls, sentences: Sequence[str], min_freq: int = 1, max_size: int | None = None
    ) -> Vocabulary:
        counts = Counter(token for sentence in sentences for token in sentence.split())
        words = [
            token
            for token, count in counts.most_common()
            if count >= min_freq and token not in SPECIAL_TOKENS
        ]
        if max_size is not None:
            words = words[: max(0, max_size - len(SPECIAL_TOKENS))]
        return cls((*SPECIAL_TOKENS, *words))

    def encode(self, sentence: str, add_boundaries: bool = False) -> list[int]:
        ids = [
            self.token_to_id.get(token, self.token_to_id[UNK_TOKEN])
            for token in sentence.split()
        ]
        if add_boundaries:
            ids = [self.token_to_id[BOS_TOKEN], *ids, self.token_to_id[EOS_TOKEN]]
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        ignored = {PAD_TOKEN, BOS_TOKEN, EOS_TOKEN}
        words: list[str] = []
        for index in ids:
            token = self.tokens[index]
            if token == EOS_TOKEN:
                break
            if token not in ignored and token != UNK_TOKEN:
                words.append(token)
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.tokens)


def read_parallel_file(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            columns = line.rstrip("\r\n").split("\t")
            if len(columns) != 2 or not all(column.strip() for column in columns):
                raise ValueError(
                    f"{path}:{line_number}: expected non-empty English and Kannada "
                    "sentences separated by one tab"
                )
            pairs.append((columns[0].strip(), columns[1].strip()))
    if not pairs:
        raise ValueError(f"{path}: no parallel sentence pairs found")
    return pairs


class ParallelTextDataset(Dataset[tuple[list[int], list[int]]]):
    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        source_vocab: Vocabulary,
        target_vocab: Vocabulary,
    ) -> None:
        self.examples = [
            (
                source_vocab.encode(source, add_boundaries=True),
                target_vocab.encode(target, add_boundaries=True),
            )
            for source, target in pairs
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        return self.examples[index]


def make_collate_fn(source_pad_id: int, target_pad_id: int):
    def collate(
        examples: Sequence[tuple[list[int], list[int]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source_lengths = torch.tensor([len(source) for source, _ in examples])
        source_width = int(source_lengths.max().item())
        target_width = max(len(target) for _, target in examples)
        source_batch = torch.full(
            (len(examples), source_width), source_pad_id, dtype=torch.long
        )
        target_batch = torch.full(
            (len(examples), target_width), target_pad_id, dtype=torch.long
        )
        for index, (source, target) in enumerate(examples):
            source_batch[index, : len(source)] = torch.tensor(source)
            target_batch[index, : len(target)] = torch.tensor(target)
        return source_batch, source_lengths, target_batch

    return collate


class AttentionSeq2Seq(nn.Module):
    def __init__(
        self,
        source_vocab_size: int,
        target_vocab_size: int,
        embedding_size: int,
        hidden_size: int,
        source_pad_id: int,
    ) -> None:
        super().__init__()
        self.source_pad_id = source_pad_id
        self.source_embedding = nn.Embedding(
            source_vocab_size, embedding_size, padding_idx=source_pad_id
        )
        self.target_embedding = nn.Embedding(target_vocab_size, embedding_size)
        self.encoder = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.attention_encoder = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention_decoder = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention_score = nn.Linear(hidden_size, 1, bias=False)
        self.decoder = nn.LSTM(
            embedding_size + hidden_size, hidden_size, batch_first=True
        )
        self.output = nn.Linear(hidden_size * 2, target_vocab_size)

    def encode(
        self, source: torch.Tensor, source_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        embedded = self.source_embedding(source)
        packed = pack_padded_sequence(
            embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, state = self.encoder(packed)
        encoder_outputs, _ = pad_packed_sequence(
            packed_outputs, batch_first=True, total_length=source.shape[1]
        )
        return encoder_outputs, state

    def decode_step(
        self,
        previous_token: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        encoder_outputs: torch.Tensor,
        source_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        query = state[0][-1]
        scores = self.attention_score(
            torch.tanh(
                self.attention_encoder(encoder_outputs)
                + self.attention_decoder(query).unsqueeze(1)
            )
        ).squeeze(-1)
        scores = scores.masked_fill(~source_mask, torch.finfo(scores.dtype).min)
        attention_weights = torch.softmax(scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)

        embedded = self.target_embedding(previous_token).unsqueeze(1)
        decoder_output, next_state = self.decoder(
            torch.cat((embedded, context), dim=-1), state
        )
        logits = self.output(
            torch.cat((decoder_output.squeeze(1), context.squeeze(1)), dim=-1)
        )
        return logits, next_state

    def forward(
        self,
        source: torch.Tensor,
        source_lengths: torch.Tensor,
        target_input: torch.Tensor,
    ) -> torch.Tensor:
        encoder_outputs, state = self.encode(source, source_lengths)
        source_mask = source.ne(self.source_pad_id)
        logits: list[torch.Tensor] = []
        for step in range(target_input.shape[1]):
            step_logits, state = self.decode_step(
                target_input[:, step], state, encoder_outputs, source_mask
            )
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.inference_mode()
    def translate(
        self,
        source_ids: Sequence[int],
        bos_id: int,
        eos_id: int,
        device: torch.device,
        max_length: int,
    ) -> list[int]:
        self.eval()
        source = torch.tensor([source_ids], dtype=torch.long, device=device)
        source_lengths = torch.tensor([len(source_ids)])
        encoder_outputs, state = self.encode(source, source_lengths)
        source_mask = source.ne(self.source_pad_id)
        previous_token = torch.tensor([bos_id], dtype=torch.long, device=device)
        result: list[int] = []
        for _ in range(max_length):
            logits, state = self.decode_step(
                previous_token, state, encoder_outputs, source_mask
            )
            next_token = int(logits.argmax(dim=-1).item())
            if next_token == eos_id:
                break
            result.append(next_token)
            previous_token = torch.tensor([next_token], dtype=torch.long, device=device)
        return result


def split_pairs(
    pairs: Sequence[tuple[str, str]], validation_fraction: float, seed: int
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation fraction must be in [0, 1)")
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) < 2 or validation_fraction == 0:
        return shuffled, []
    validation_size = max(1, int(len(shuffled) * validation_fraction))
    validation_size = min(validation_size, len(shuffled) - 1)
    return shuffled[validation_size:], shuffled[:validation_size]


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def make_model(
    source_vocab: Vocabulary,
    target_vocab: Vocabulary,
    embedding_size: int,
    hidden_size: int,
) -> AttentionSeq2Seq:
    return AttentionSeq2Seq(
        len(source_vocab),
        len(target_vocab),
        embedding_size,
        hidden_size,
        source_vocab.token_to_id[PAD_TOKEN],
    )


def run_epoch(
    model: AttentionSeq2Seq,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    batches = 0
    for source, source_lengths, target in loader:
        source = source.to(device)
        target = target.to(device)
        target_input = target[:, :-1]
        target_expected = target[:, 1:]
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(source, source_lengths, target_input)
            loss = loss_function(
                logits.reshape(-1, logits.shape[-1]), target_expected.reshape(-1)
            )
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total_loss += float(loss.item())
        batches += 1
    return total_loss / batches


def save_checkpoint(
    path: Path,
    model: AttentionSeq2Seq,
    source_vocab: Vocabulary,
    target_vocab: Vocabulary,
    embedding_size: int,
    hidden_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "source_tokens": source_vocab.tokens,
            "target_tokens": target_vocab.tokens,
            "embedding_size": embedding_size,
            "hidden_size": hidden_size,
            "model_state": model.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path, device: torch.device
) -> tuple[AttentionSeq2Seq, Vocabulary, Vocabulary]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    source_vocab = Vocabulary(checkpoint["source_tokens"])
    target_vocab = Vocabulary(checkpoint["target_tokens"])
    model = make_model(
        source_vocab,
        target_vocab,
        checkpoint["embedding_size"],
        checkpoint["hidden_size"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, source_vocab, target_vocab


def train(args: argparse.Namespace) -> None:
    pairs = read_parallel_file(args.data)
    train_pairs, validation_pairs = split_pairs(
        pairs, args.validation_fraction, args.seed
    )
    source_vocab = Vocabulary.build(
        [source for source, _ in train_pairs], args.min_freq, args.max_vocab
    )
    target_vocab = Vocabulary.build(
        [target for _, target in train_pairs], args.min_freq, args.max_vocab
    )
    collate = make_collate_fn(
        source_vocab.token_to_id[PAD_TOKEN], target_vocab.token_to_id[PAD_TOKEN]
    )
    train_loader = DataLoader(
        ParallelTextDataset(train_pairs, source_vocab, target_vocab),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    validation_loader = (
        DataLoader(
            ParallelTextDataset(validation_pairs, source_vocab, target_vocab),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
        )
        if validation_pairs
        else None
    )

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    model = make_model(
        source_vocab, target_vocab, args.embedding_size, args.hidden_size
    ).to(device)
    loss_function = nn.CrossEntropyLoss(
        ignore_index=target_vocab.token_to_id[PAD_TOKEN]
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_validation_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, loss_function, device, optimizer)
        if validation_loader is not None:
            validation_loss = run_epoch(
                model, validation_loader, loss_function, device
            )
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"train_loss={train_loss:.4f} validation_loss={validation_loss:.4f}"
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                save_checkpoint(
                    args.model,
                    model,
                    source_vocab,
                    target_vocab,
                    args.embedding_size,
                    args.hidden_size,
                )
        else:
            print(f"Epoch {epoch}/{args.epochs} train_loss={train_loss:.4f}")
    if validation_loader is None:
        save_checkpoint(
            args.model,
            model,
            source_vocab,
            target_vocab,
            args.embedding_size,
            args.hidden_size,
        )
    print(f"Saved model to {args.model}")


def translate_text(
    model: AttentionSeq2Seq,
    source_vocab: Vocabulary,
    target_vocab: Vocabulary,
    text: str,
    device: torch.device,
    max_length: int,
) -> str:
    encoded = source_vocab.encode(text, add_boundaries=True)
    token_ids = model.translate(
        encoded,
        target_vocab.token_to_id[BOS_TOKEN],
        target_vocab.token_to_id[EOS_TOKEN],
        device,
        max_length,
    )
    return target_vocab.decode(token_ids)


def evaluate(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    model, source_vocab, target_vocab = load_checkpoint(args.model, device)
    pairs = read_parallel_file(args.data)
    predictions = [
        translate_text(
            model, source_vocab, target_vocab, source, device, args.max_length
        )
        for source, _ in pairs
    ]
    references = [target for _, target in pairs]
    score = sacrebleu.corpus_bleu(
        predictions, [references], tokenize="none"
    ).score
    print(f"BLEU: {score:.2f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="English-to-Kannada translation with an LSTM and additive attention."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="train from a tab-separated corpus")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--model", type=Path, default=Path("english-kannada.pt"))
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--embedding-size", type=int, default=256)
    train_parser.add_argument("--hidden-size", type=int, default=256)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--validation-fraction", type=float, default=0.1)
    train_parser.add_argument("--min-freq", type=int, default=1)
    train_parser.add_argument("--max-vocab", type=int, default=30000)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    train_parser.set_defaults(handler=train)

    translate_parser = commands.add_parser("translate", help="translate one sentence")
    translate_parser.add_argument("--model", type=Path, required=True)
    translate_parser.add_argument("--text", required=True)
    translate_parser.add_argument("--max-length", type=int, default=80)
    translate_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    translate_parser.set_defaults(handler=_translate_command)

    evaluate_parser = commands.add_parser("evaluate", help="compute corpus BLEU")
    evaluate_parser.add_argument("--model", type=Path, required=True)
    evaluate_parser.add_argument("--data", type=Path, required=True)
    evaluate_parser.add_argument("--max-length", type=int, default=80)
    evaluate_parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    evaluate_parser.set_defaults(handler=evaluate)
    return parser


def _translate_command(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    model, source_vocab, target_vocab = load_checkpoint(args.model, device)
    print(
        translate_text(
            model, source_vocab, target_vocab, args.text, device, args.max_length
        )
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
