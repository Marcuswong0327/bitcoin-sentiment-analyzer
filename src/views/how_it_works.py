"""How it works: pipeline, limitations and user guide."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    st.title("How it works")

    st.subheader("Pipeline")
    steps = [
        ("1. Clean", "Lower-case, remove URLs and mentions, keep hashtag words, keep letters only, drop stop-words except no, not, nor and against, then lemmatise."),
        ("2. Label", "Training only. VADER scored the original text after URL and mention removal. Compound of 0.05 or more is Positive, minus 0.05 or less is Negative, otherwise Neutral."),
        ("3. Word2Vec", "A 100-dimension Word2Vec model trained on the training split initialised the embedding. The embedding was then fine-tuned."),
        ("4. Encode", "Words become vocabulary ids. The last 27 tokens are kept and padded on the left."),
        ("5. Branches", "Conv1D, LSTM and GRU read the same embedded sequence. Their outputs are concatenated."),
        ("6. Softmax", "Five metadata features pass through a small dense branch, join the text vector, and a softmax returns three class probabilities."),
    ]
    row1 = st.columns(3)
    row2 = st.columns(3)
    for column, (title, body) in zip(list(row1) + list(row2), steps):
        column.markdown(
            f'<div class="pipe-step"><strong>{title}</strong><p class="small-muted">{body}</p></div>',
            unsafe_allow_html=True,
        )

    st.write(
        "Cleaning, then VADER labels during training, then Word2Vec, then the parallel "
        "Conv1D, LSTM and GRU branches with metadata, then softmax."
    )

    st.subheader("Explanation")
    st.write(
        "A tweet is reduced to cleaned words, looked up in a 50,000-token vocabulary and "
        "turned into 100-dimension vectors. Conv1D, LSTM and GRU read the same sequence. "
        "Scaled metadata joins that text vector, and the model returns Negative, Neutral "
        "and Positive probabilities."
    )
    st.write(
        "The Analyse page masks each known word in turn. If the predicted-class probability "
        "falls, that word supported the prediction."
    )

    st.subheader("Limitations")
    st.markdown(
        """
        - Labels are VADER-generated, not human annotations. Agreement with the dataset's binary sentiment is moderate (Cohen's kappa = 0.4250).
        - The model can therefore reproduce lexicon cues more than genuine market opinion.
        - User metadata adds no benefit once the text is used.
        - Word2Vec initialisation did not beat random initialisation.
        - The Parallel Hybrid is competitive with other deep models, and it is not the best model in the benchmark.
        - Live predictions use one seed-42 model, whereas the dashboard headlines average five seeds.
        - Collection covers February to August 2021 and is uneven, with long gaps from March to June.
        - Tweets with fewer than 3 cleaned words, or with many unknown words, are outside the training regime.
        - This tool is a research demonstration. It is not investment advice.
        """
    )

    st.subheader("User guide")
    st.markdown(
        """
        1. **Analyse a Tweet.** Paste a tweet or choose an example. Add metadata only if you have it. Hashtags are counted from the text unless you set the count.
        2. **Read the result.** Check the label, confidence, probability chart and cleaned text.
        3. **Read the explanation.** Highlighted words show which cleaned tokens moved the prediction.
        4. **Batch Analysis.** Upload a CSV, choose the text column, and download the scored table. A date column adds the timeline chart.
        5. **Model Results Dashboard.** Benchmark, ablation and explainability results.
        """
    )
