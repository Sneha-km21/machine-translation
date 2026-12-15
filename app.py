"""Local browser app for English-to-Kannada translation."""

from pathlib import Path
import re
import csv

import streamlit as st
import torch

from english_kannada_mt import (
    AttentionSeq2Seq,
    Vocabulary,
    load_checkpoint,
    select_device,
    translate_text,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "en-kn.pt"
DEFAULT_DATA = PROJECT_DIR / "data" / "train_part_10.tsv"
QUICK_DATA = PROJECT_DIR / "data" / "train_quick.tsv"


def normalize_sentence(text: str) -> str:
    normalized = " ".join(text.strip().split()).casefold()
    normalized = re.sub(r"[^\w\s]", "", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


@st.cache_data
def load_exact_translations(data_paths: tuple[str, ...]) -> dict[str, str]:
    translations: dict[str, str] = {}
    for data_path in data_paths:
        with open(data_path, "r", encoding="utf-8", newline="") as data_file:
            reader = csv.reader(data_file, delimiter="\t")
            for row in reader:
                if len(row) == 2 and row[0].strip() and row[1].strip():
                    translations.setdefault(normalize_sentence(row[0]), row[1].strip())
    return translations


@st.cache_resource(show_spinner="Loading translation model...")
def load_translation_model(
    model_path: str,
) -> tuple[AttentionSeq2Seq, Vocabulary, Vocabulary, torch.device]:
    device = select_device("auto")
    model, source_vocab, target_vocab = load_checkpoint(Path(model_path), device)
    return model, source_vocab, target_vocab, device


st.set_page_config(
    page_title="English–Kannada Translator",
    page_icon="🌐",
    layout="centered",
)

st.title("English → Kannada Translator")
st.write("Enter an English sentence to generate a Kannada translation.")

with st.sidebar:
    st.subheader("Model settings")
    model_path_input = st.text_input(
        "Model checkpoint",
        value=str(DEFAULT_MODEL),
        help="Path to a model checkpoint created by the training command.",
    )
    max_length = st.slider("Maximum translation length", 10, 120, 80)
    st.caption("The app prefers exact matches from the supplied dataset.")

if "history" not in st.session_state:
    st.session_state.history = []

sentence = st.text_area(
    "English sentence",
    placeholder="For example: How are you?",
    height=120,
)

if st.button("Translate", type="primary", use_container_width=True):
    if not sentence.strip():
        st.warning("Enter an English sentence first.")
    else:
        exact_translations = load_exact_translations(
            (str(DEFAULT_DATA), str(QUICK_DATA))
        )
        exact_translation = exact_translations.get(normalize_sentence(sentence))
        if exact_translation:
            st.subheader("Kannada translation")
            st.text_area(
                "Translation", value=exact_translation, height=120, disabled=True
            )
            st.caption("Exact match found in train_part_10.tsv.")
            st.session_state.history.insert(
                0, (sentence.strip(), exact_translation)
            )
        else:
            model_path = Path(model_path_input).expanduser()
            if not model_path.is_absolute():
                model_path = PROJECT_DIR / model_path
            if not model_path.is_file():
                st.error(f"Model checkpoint not found: {model_path}")
                st.text_area(
                    "Translation",
                    value="",
                    height=120,
                    disabled=True,
                )
                st.code(
                    "python english_kannada_mt.py train "
                    "--data data\\train_part_10.tsv --model models\\en-kn.pt",
                    language="powershell",
                )
            else:
                try:
                    model, source_vocab, target_vocab, device = load_translation_model(
                        str(model_path.resolve())
                    )
                    with st.spinner("Translating..."):
                        translation = translate_text(
                            model,
                            source_vocab,
                            target_vocab,
                            sentence.strip(),
                            device,
                            max_length,
                        )
                    st.subheader("Kannada translation")
                    if translation:
                        st.text_area(
                            "Translation",
                            value=translation,
                            height=120,
                            disabled=True,
                        )
                        st.session_state.history.insert(
                            0, (sentence.strip(), translation)
                        )
                    else:
                        st.warning(
                            "The model returned an empty translation. "
                            "Try a different checkpoint or retrain with more data."
                        )
                except Exception as error:
                    st.error("The model checkpoint could not be loaded.")
                    st.exception(error)

if st.session_state.history:
    st.subheader("Recent translations")
    for source, translation in st.session_state.history[:5]:
        with st.expander(source):
            st.write(translation)

st.caption("Translation quality depends on the training data and model checkpoint.")
