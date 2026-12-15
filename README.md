# English-to-Kannada Machine Translation

A command-line sequence-to-sequence translator using an LSTM encoder, additive
attention, and an LSTM decoder. It includes vocabulary building, padding and
masking, greedy translation, and corpus BLEU evaluation.

## Dataset

Prepare a UTF-8 tab-separated file with one aligned sentence pair per line:

```text
How are you?	ನೀವು ಹೇಗಿದ್ದೀರಿ?
Good morning.	ಶುಭೋದಯ.
```

Use a properly licensed English-Kannada parallel corpus, such as a suitable
English-Kannada subset of Samanantar or OPUS. Check the dataset's terms and
retain only aligned, non-empty sentence pairs. Keep evaluation sentences
separate from training data; do not report BLEU on the training set as a
generalization score. The project does not download or redistribute a corpus.

Tokenization uses whitespace boundaries and preserves punctuation and casing.
The same preprocessing is applied to source and target text; unseen words map
to `<unk>`.

## Setup

Python 3.10 or later is recommended. Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Browser app

Start the local translation app:

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. The app uses `models\en-kn.pt` by
default; use the model settings in the sidebar to select a different checkpoint.
If you do not have a checkpoint yet, train one with the command below.

## Train

```powershell
python english_kannada_mt.py train --data data\train.tsv --model models\en-kn.pt
```

Training reserves 10% of the supplied pairs for validation by default and saves
the checkpoint with the best validation loss. For a corpus with a separate
validation set, combine only the training and validation pairs in the input;
keep the final test set separate.

Useful options include `--epochs`, `--batch-size`, `--hidden-size`,
`--embedding-size`, `--validation-fraction`, and `--device cpu|cuda|auto`.

## Translate

```powershell
python english_kannada_mt.py translate --model models\en-kn.pt --text "How are you?"
```

## Evaluate

The evaluation file must use the same two-column TSV format, with the English
source followed by its Kannada reference. Evaluation reports corpus BLEU using
SacreBLEU with no additional tokenizer, appropriate for whitespace-tokenized
Kannada output.

```powershell
python english_kannada_mt.py evaluate --model models\en-kn.pt --data data\test.tsv
```
