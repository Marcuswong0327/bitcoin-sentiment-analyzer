"""Batch analysis of many tweets."""

from __future__ import annotations

from collections import Counter
from io import StringIO

import pandas as pd
import streamlit as st

from src.charts import sentiment_distribution, sentiment_over_time
from src.inference import predict_texts
from src.paths import DATA_DIR
from src.preprocess import (
    META_COLS,
    clean_one,
    count_hashtags_from_column,
    count_hashtags_from_text,
    default_raw_metadata,
    parse_verified,
)

MAX_ROWS = 10_000
TEXT_CANDIDATES = ["text", "tweet", "content", "message", "cleanText", "cleaned_text"]
DATE_CANDIDATES = ["date", "created_at", "timestamp", "datetime", "time", "tweet_date"]
SAMPLE_PATH = DATA_DIR / "sample_tweets.csv"


@st.cache_resource(show_spinner="Loading the seed-42 hybrid model…")
def _cached_model():
    from src.inference import load_model

    return load_model()


def _guess_column(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _build_metadata(frame: pd.DataFrame, texts: pd.Series) -> tuple[pd.DataFrame, bool, list[str]]:
    defaults = default_raw_metadata()
    notes: list[str] = []
    present = [column for column in META_COLS if column in frame.columns]
    hashtags_col = "hashtags" if "hashtags" in frame.columns else None
    if not present and hashtags_col is None:
        notes.append("No metadata columns were found. Training-mean metadata will be used.")
        return pd.DataFrame(), True, notes

    meta = pd.DataFrame(index=frame.index)
    for column in ("user_followers", "user_friends", "user_favourites"):
        if column in frame.columns:
            meta[column] = pd.to_numeric(frame[column], errors="coerce")
        else:
            meta[column] = defaults[column]
            notes.append(f"{column} was not in the file, so the training-average value was used.")
    if "user_favourites" in frame.columns:
        meta["user_favourites"] = meta["user_favourites"].fillna(0)
    meta["user_followers"] = meta["user_followers"].fillna(defaults["user_followers"])
    meta["user_friends"] = meta["user_friends"].fillna(defaults["user_friends"])

    if "user_verified" in frame.columns:
        meta["user_verified"] = frame["user_verified"].map(parse_verified)
    else:
        meta["user_verified"] = 0
        notes.append("user_verified was not in the file, so accounts were treated as unverified.")

    if "n_hashtags" in frame.columns:
        meta["n_hashtags"] = pd.to_numeric(frame["n_hashtags"], errors="coerce").fillna(0)
    elif hashtags_col is not None:
        meta["n_hashtags"] = frame[hashtags_col].map(count_hashtags_from_column)
        notes.append("Hashtag counts were taken from the original hashtags column, matching training.")
    else:
        meta["n_hashtags"] = texts.map(count_hashtags_from_text)
        notes.append("Hashtag counts were estimated from #tokens in the tweet text.")
    return meta[META_COLS], False, notes


def _top_words(cleaned: pd.Series, labels: pd.Series, n: int = 8) -> pd.DataFrame:
    rows = []
    for label in ("Negative", "Neutral", "Positive"):
        counter: Counter[str] = Counter()
        for text in cleaned[labels == label]:
            counter.update(str(text).split())
        for word, count in counter.most_common(n):
            rows.append({"Sentiment": label, "Word": word, "Count": count})
    return pd.DataFrame(rows)


def render() -> None:
    st.title("Batch Analysis")
    st.write(
        "Score many tweets at once. Upload a CSV, or paste one tweet per line. "
        f"The app processes up to {MAX_ROWS:,} rows in batches."
    )

    sample_bytes = SAMPLE_PATH.read_bytes()
    st.download_button(
        "Download sample CSV",
        data=sample_bytes,
        file_name="sample_tweets.csv",
        mime="text/csv",
        help="A small file with text, date and metadata columns, including the smoke-test examples.",
    )

    upload_tab, paste_tab = st.tabs(["Upload a CSV", "Paste tweets"])
    source_frame: pd.DataFrame | None = None
    text_column = None
    date_column = None

    with upload_tab:
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded is not None:
            try:
                source_frame = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"The CSV could not be read: {exc}")
                source_frame = None
            if source_frame is not None:
                if source_frame.empty:
                    st.warning("The uploaded file has no rows.")
                    source_frame = None
                else:
                    columns = list(source_frame.columns)
                    guessed = _guess_column(columns, TEXT_CANDIDATES) or columns[0]
                    text_column = st.selectbox(
                        "Text column",
                        columns,
                        index=columns.index(guessed),
                    )
                    guessed_date = _guess_column(columns, DATE_CANDIDATES)
                    date_options = ["(none)"] + columns
                    date_choice = st.selectbox(
                        "Date column (optional)",
                        date_options,
                        index=date_options.index(guessed_date) if guessed_date else 0,
                    )
                    date_column = None if date_choice == "(none)" else date_choice
                    st.caption(f"{len(source_frame):,} rows · columns: {', '.join(columns)}")

    with paste_tab:
        pasted = st.text_area(
            "One tweet per line",
            height=180,
            placeholder="Bitcoin looks strong today\nThe crash is terrible and I am worried",
        )
        if pasted.strip() and source_frame is None:
            lines = [line.strip() for line in pasted.splitlines() if line.strip()]
            source_frame = pd.DataFrame({"text": lines})
            text_column = "text"
            st.caption(f"{len(lines):,} tweets ready to score. Training-mean metadata will be used.")

    if source_frame is None or text_column is None:
        st.info("Upload the sample CSV or paste tweets to begin.")
        return

    if st.button("Run batch analysis", type="primary"):
        work = source_frame.copy()
        if len(work) > MAX_ROWS:
            st.warning(
                f"The file has {len(work):,} rows. Only the first {MAX_ROWS:,} rows will be scored."
            )
            work = work.head(MAX_ROWS).copy()

        texts = work[text_column].fillna("").astype(str)
        empty_mask = texts.str.strip().eq("")
        if empty_mask.all():
            st.error("Every selected text cell is empty.")
            return

        meta, use_mean, notes = _build_metadata(work, texts)
        for note in notes:
            st.caption(note)

        _cached_model()
        progress = st.progress(0.0, text="Scoring tweets…")

        def _update(fraction: float) -> None:
            progress.progress(min(max(fraction, 0.0), 1.0), text="Scoring tweets…")

        predictions = predict_texts(
            texts.tolist(),
            metadata_frame=None if use_mean else meta,
            use_mean_metadata=use_mean,
            batch_size=512,
            progress_callback=_update,
        )
        progress.progress(1.0, text="Finished")

        results = work.reset_index(drop=True).copy()
        results.insert(0, "row_id", range(1, len(results) + 1))
        for column in predictions.columns:
            results[column] = predictions[column].values
        if date_column:
            results["_parsed_date"] = pd.to_datetime(results[date_column], errors="coerce")

        st.session_state["batch_results"] = results
        st.session_state["batch_date_column"] = date_column

    results = st.session_state.get("batch_results")
    if results is None:
        return

    scored = results[results["n_cleaned_tokens"] > 0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tweets scored", f"{len(results):,}")
    if len(scored):
        share = scored["predicted_label"].value_counts(normalize=True)
        k2.metric("Positive", f"{share.get('Positive', 0):.1%}")
        k3.metric("Neutral", f"{share.get('Neutral', 0):.1%}")
        k4.metric("Negative", f"{share.get('Negative', 0):.1%}")
    else:
        k2.metric("Positive", "—")
        k3.metric("Neutral", "—")
        k4.metric("Negative", "—")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(sentiment_distribution(results["predicted_label"]), width="stretch")
    with chart_right:
        date_column = st.session_state.get("batch_date_column")
        if date_column and date_column in results.columns:
            timeline = sentiment_over_time(results, date_column)
            if timeline is None:
                st.info("A date column was selected, but no valid dates could be parsed.")
            else:
                st.plotly_chart(timeline, width="stretch")
        else:
            st.info("Add a date column to see predicted sentiment over time.")

    st.subheader("Top cleaned words by predicted sentiment")
    top = _top_words(results["cleaned_text"], results["predicted_label"])
    if top.empty:
        st.write("No cleaned words were available.")
    else:
        st.dataframe(top, width="stretch", hide_index=True)

    st.subheader("Results")
    display_cols = [
        column
        for column in [
            "row_id",
            text_column if text_column in results.columns else None,
            "predicted_label",
            "confidence",
            "prob_negative",
            "prob_neutral",
            "prob_positive",
            "cleaned_text",
        ]
        if column
    ]
    extra = [column for column in results.columns if column not in display_cols and column != "_parsed_date"]
    st.dataframe(results[display_cols + extra], width="stretch", hide_index=True)

    csv_buffer = StringIO()
    results.drop(columns=["_parsed_date"], errors="ignore").to_csv(csv_buffer, index=False)
    st.download_button(
        "Download results as CSV",
        data=csv_buffer.getvalue().encode("utf-8"),
        file_name="bitcoin_sentiment_batch_results.csv",
        mime="text/csv",
    )

    short = results[results["n_cleaned_tokens"] < 3]
    if len(short):
        st.caption(
            f"{len(short):,} row(s) had fewer than 3 cleaned words. Training excluded such tweets."
        )
    unknown = results[results["unknown_token_share"] >= 0.5]
    if len(unknown):
        st.caption(
            f"{len(unknown):,} row(s) had at least half of their cleaned words missing from the vocabulary."
        )
