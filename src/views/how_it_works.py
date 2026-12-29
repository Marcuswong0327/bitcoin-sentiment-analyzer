"""How it works: pipeline, limitations and user guide."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    st.title("How it works")
    st.write(
        "The app follows the same cleaning, encoding and metadata steps that were used to train "
        "the saved seed-42 model."
    )

    st.subheader("Pipeline")
    steps = [
        ("1. Clean", "Lower-case, remove URLs and mentions, keep hashtag words, keep letters only, drop stop-words except no/not/nor/against, then lemmatise."),
        ("2. Label (training)", "VADER scored the original text after URL and mention removal. Compound ≥ 0.05 Positive, ≤ −0.05 Negative, otherwise Neutral."),
        ("3. Word2Vec 100-d", "A 100-dimension Word2Vec model trained on the training split initialised the embedding. The embedding was then fine-tuned."),
        ("4. Encode", "Words become vocabulary ids. The last 27 tokens are kept and padded on the left."),
        ("5. Parallel branches", "Conv1D, LSTM and GRU read the same embedded sequence. Their outputs are concatenated."),
        ("6. Metadata + softmax", "Five metadata features pass through a small dense branch, join the text vector, and a softmax returns three class probabilities."),
    ]
    row1 = st.columns(3)
    row2 = st.columns(3)
    for column, (title, body) in zip(list(row1) + list(row2), steps):
        column.markdown(
            f'<div class="pipe-step"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        **Flow:** cleaning → VADER labels (training only) → Word2Vec 100-d → parallel Conv1D / LSTM / GRU
        branches + metadata → softmax.
        """
    )

    st.subheader("Short explanation")
    st.write(
        "A tweet is first reduced to a short sequence of cleaned words. Those words are looked up "
        "in a 50,000-token vocabulary and turned into 100-dimension vectors. Three neural branches "
        "then read the same sequence in parallel: Conv1D looks for local phrases, while LSTM and GRU "
        "read the sequence in order. Account metadata is scaled and passed through a small dense layer. "
        "The combined representation produces Negative, Neutral and Positive probabilities."
    )
    st.write(
        "The explanation on the Analyse page uses token occlusion. Each known word is masked in turn. "
        "If the predicted-class probability falls, that word supported the prediction."
    )

    st.subheader("Limitations")
    st.markdown(
        """
        - Labels are VADER-generated, not human annotations. Agreement with the dataset's binary sentiment is moderate (Cohen's κ = 0.4250).
        - The model can therefore reproduce lexicon cues more than genuine market opinion.
        - User metadata adds no benefit once the text is used.
        - Word2Vec initialisation did not beat random initialisation.
        - The Parallel Hybrid is competitive with other deep models, and it is not the best model in the benchmark.
        - Live predictions use one seed-42 model, whereas the dashboard headlines average five seeds.
        - Collection covers February–August 2021 and is uneven, with long gaps from March to June.
        - Tweets with fewer than 3 cleaned words, or with many unknown words, are outside the training regime.
        - This tool is a research demonstration. It is not investment advice.
        """
    )

    st.subheader("Short user guide")
    st.markdown(
        """
        1. **Analyse a Tweet.** Paste a post or click an example. Open the metadata panel only if you have follower, friend, favourite or verification details. Hashtags are counted from the text unless you override the count.
        2. **Read the result.** Check the label, confidence and probability chart. Confirm that the cleaned text still contains the words you care about.
        3. **Read the explanation.** Highlighted words show which cleaned tokens moved the predicted-class probability.
        4. **Batch Analysis.** Download the sample CSV, upload a file, choose the text column, and download the scored table. A date column unlocks the timeline chart.
        5. **Model Results Dashboard.** Use this page in the examination demo to show the verified benchmark, ablation and explainability results.
        """
    )
