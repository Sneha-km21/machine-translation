import unittest

import torch

from english_kannada_mt import (
    AttentionSeq2Seq,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    Vocabulary,
    split_pairs,
)


class VocabularyTests(unittest.TestCase):
    def test_round_trip_and_unknown_words(self) -> None:
        vocabulary = Vocabulary.build(["hello ಕನ್ನಡ"])
        encoded = vocabulary.encode("hello unknown", add_boundaries=True)

        self.assertEqual(encoded[0], vocabulary.token_to_id[BOS_TOKEN])
        self.assertEqual(encoded[-1], vocabulary.token_to_id[EOS_TOKEN])
        self.assertEqual(encoded[2], vocabulary.token_to_id[UNK_TOKEN])
        self.assertEqual(vocabulary.decode(encoded), "hello")
        self.assertIn(PAD_TOKEN, vocabulary.token_to_id)


class AttentionModelTests(unittest.TestCase):
    def test_forward_returns_a_logit_for_each_decoder_input(self) -> None:
        model = AttentionSeq2Seq(
            source_vocab_size=12,
            target_vocab_size=14,
            embedding_size=8,
            hidden_size=10,
            source_pad_id=0,
        )
        source = torch.tensor([[2, 5, 3, 0], [2, 6, 7, 3]])
        source_lengths = torch.tensor([3, 4])
        target_input = torch.tensor([[2, 8, 9], [2, 10, 11]])

        logits = model(source, source_lengths, target_input)

        self.assertEqual(tuple(logits.shape), (2, 3, 14))


class SplitTests(unittest.TestCase):
    def test_split_is_deterministic_and_keeps_training_data(self) -> None:
        pairs = [(f"source {index}", f"target {index}") for index in range(10)]

        train_a, validation_a = split_pairs(pairs, 0.2, seed=7)
        train_b, validation_b = split_pairs(pairs, 0.2, seed=7)

        self.assertEqual((train_a, validation_a), (train_b, validation_b))
        self.assertEqual(len(train_a), 8)
        self.assertEqual(len(validation_a), 2)
        self.assertFalse(set(train_a) & set(validation_a))

    def test_single_pair_has_no_validation_split(self) -> None:
        pairs = [("hello", "ನಮಸ್ಕಾರ")]

        self.assertEqual(split_pairs(pairs, 0.1, seed=1), (pairs, []))


if __name__ == "__main__":
    unittest.main()
