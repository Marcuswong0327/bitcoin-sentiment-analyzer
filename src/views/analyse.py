"""Analyse a single tweet."""

from __future__ import annotations

import html

import streamlit as st

from src.charts import occlusion_bar, probability_bar
from src.inference import analyse_tweet
from src.preprocess import count_hashtags_from_text, default_raw_metadata
from src.theme import SENTIMENT_COLOURS, sentiment_banner

EXAMPLES = {
    "Positive": {
        "text": (
            "@user This is an exciting chance to buy #Bitcoin! Prices look nice and the "
            "growth is worth watching https://example.com"
        ),
        "followers": 1200,
        "friends": 350,
        "favourites": 2500,
        "verified": False,
        "use_example_metadata": True,
    },
    "Neutral": {
        "text": "Bitcoin blockchain transaction was recorded on Tuesday morning according to the report",
        "use_example_metadata": False,
    },
    "Negative": {
        "text": "Bitcoin crash is terrible, this market is bad and I am worried about losing money",
        "use_example_metadata": False,
    },
}


@st.cache_resource(show_spinner="Loading the seed-42 hybrid model…")
def _cached_model():
    from src.inference import load_model

    return load_model()


def _apply_example(name: str) -> None:
    example = EXAMPLES[name]
    defaults = default_raw_metadata()
    st.session_state["tweet_text"] = example["text"]
    if example.get("use_example_metadata"):
        st.session_state["meta_followers"] = int(example["followers"])
        st.session_state["meta_friends"] = int(example["friends"])
        st.session_state["meta_favourites"] = int(example["favourites"])
        st.session_state["meta_verified"] = bool(example["verified"])
        st.session_state["meta_hashtags_override"] = False
    else:
        st.session_state["meta_followers"] = int(round(defaults["user_followers"]))
        st.session_state["meta_friends"] = int(round(defaults["user_friends"]))
        st.session_state["meta_favourites"] = int(round(defaults["user_favourites"]))
        st.session_state["meta_verified"] = False
        st.session_state["meta_hashtags_override"] = False
        st.session_state["use_mean_metadata"] = True
    if example.get("use_example_metadata"):
        st.session_state["use_mean_metadata"] = False
    st.session_state["analyse_requested"] = True


def _tint(hex_colour: str, amount: float) -> str:
    """Blend a hex colour towards white so chip text stays fully opaque."""
    hex_colour = hex_colour.lstrip("#")
    red = int(hex_colour[0:2], 16)
    green = int(hex_colour[2:4], 16)
    blue = int(hex_colour[4:6], 16)
    red = int(255 - (255 - red) * amount)
    green = int(255 - (255 - green) * amount)
    blue = int(255 - (255 - blue) * amount)
    # Darken slightly so white text remains readable on pale tints.
    red = int(red * 0.72)
    green = int(green * 0.72)
    blue = int(blue * 0.72)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _token_html(tokens: list[str], occlusion: list[dict], predicted: str) -> str:
    drops = {item["token"]: item["drop"] for item in occlusion}
    max_abs = max((abs(item["drop"]) for item in occlusion), default=0.0) or 1.0
    colour = SENTIMENT_COLOURS[predicted]
    chips = []
    for token in tokens:
        drop = drops.get(token)
        if drop is None:
            chips.append(
                f'<span class="token" style="background:#E8E2D6;color:#5C6773;">{html.escape(token)}</span>'
            )
            continue
        intensity = min(abs(drop) / max_abs, 1.0)
        # Keep a readable minimum tint. Absolute occlusion drops can be tiny
        # when the model is already highly confident.
        mix = 0.45 + 0.55 * intensity
        if drop >= 0:
            background = _tint(colour, mix)
            title = f"Supports {predicted}: drop {drop:.4f}"
        else:
            background = _tint("#6F675C", mix)
            title = f"Opposes {predicted}: drop {drop:.4f}"
        chips.append(
            f'<span class="token" title="{html.escape(title)}" '
            f'style="background:{background}; color:#FFFFFF; font-weight:600;">'
            f"{html.escape(token)}</span>"
        )
    return " ".join(chips)


def render() -> None:
    st.title("Analyse a Tweet")
    st.write(
        "Enter one Twitter/X post. The model reads the cleaned words and optional account "
        "metadata, then returns a sentiment label and a word-level explanation."
    )

    defaults = default_raw_metadata()
    if "tweet_text" not in st.session_state:
        st.session_state["tweet_text"] = EXAMPLES["Positive"]["text"]
        st.session_state["meta_followers"] = 1200
        st.session_state["meta_friends"] = 350
        st.session_state["meta_favourites"] = 2500
        st.session_state["meta_verified"] = False
        st.session_state["use_mean_metadata"] = False
        st.session_state["meta_hashtags_override"] = False

    st.caption("Example tweets from the verified smoke test. Click one to load it.")
    example_cols = st.columns(3)
    for column, name in zip(example_cols, ("Positive", "Neutral", "Negative")):
        if column.button(f"{name} example", width="stretch"):
            _apply_example(name)
            st.rerun()

    text = st.text_area(
        "Tweet text",
        key="tweet_text",
        height=140,
        placeholder="Paste a Bitcoin-related tweet here…",
        help="URLs, mentions, punctuation and emoji are removed during cleaning, matching training.",
    )
    auto_hashtags = count_hashtags_from_text(text)

    with st.expander("Optional account metadata", expanded=False):
        st.caption(
            "If you leave these at the training-average values, the metadata branch is close to "
            "its training mean. The project found that metadata adds no predictive benefit."
        )
        use_mean = st.checkbox(
            "Use training-mean metadata (ignore the fields below)",
            key="use_mean_metadata",
            help="Sets the five scaled metadata features to zero, which is the training mean.",
        )
        c1, c2, c3 = st.columns(3)
        followers = c1.number_input(
            "Followers",
            min_value=0,
            step=1,
            key="meta_followers",
            help="user_followers. Training dropped rows with missing followers.",
        )
        friends = c2.number_input(
            "Friends / following",
            min_value=0,
            step=1,
            key="meta_friends",
        )
        favourites = c3.number_input(
            "Favourites",
            min_value=0,
            step=1,
            key="meta_favourites",
        )
        c4, c5 = st.columns(2)
        verified = c4.checkbox("Verified account", key="meta_verified")
        override = c5.checkbox(
            "Override hashtag count",
            key="meta_hashtags_override",
            help="By default the app counts #hashtags in the tweet text.",
        )
        if override:
            hashtags = st.number_input("Hashtag count", min_value=0, step=1, value=auto_hashtags)
        else:
            hashtags = auto_hashtags
            st.caption(f"Hashtags counted from the text: **{auto_hashtags}**")

    analyse = st.button("Analyse tweet", type="primary")
    if st.session_state.pop("analyse_requested", False):
        analyse = True

    if not analyse:
        st.info("Choose an example or paste a tweet, then select **Analyse tweet**.")
        return

    if not str(text).strip():
        st.markdown(
            '<div class="warn-box">Please enter a tweet before analysing. Empty input cannot be scored.</div>',
            unsafe_allow_html=True,
        )
        return

    _cached_model()
    metadata = {
        "user_followers": float(followers),
        "user_friends": float(friends),
        "user_favourites": float(favourites),
        "user_verified": int(bool(verified)),
        "n_hashtags": int(hashtags),
    }
    with st.spinner("Cleaning the tweet and running the hybrid model…"):
        result = analyse_tweet(
            text,
            metadata=None if use_mean else metadata,
            use_mean_metadata=use_mean,
            explain=True,
        )

    if not result["tokens"]:
        st.markdown(
            '<div class="warn-box">After cleaning, no usable words remained. '
            "The model needs English words of at least two letters after stop-word removal.</div>",
            unsafe_allow_html=True,
        )
        st.write("Cleaned text:", result["clean"] or "*(empty)*")
        return

    if len(result["tokens"]) < 3:
        st.warning(
            "Fewer than 3 cleaned words remain. Training kept only tweets with at least "
            "3 cleaned words, so this prediction may be unstable."
        )
    if result["coverage"]["mostly_unknown"]:
        unknown = ", ".join(result["coverage"]["unknown_tokens"][:8]) or "—"
        st.markdown(
            f'<div class="warn-box">Most cleaned words are unknown to the training vocabulary '
            f"({result['coverage']['n_unknown']} of {result['coverage']['n_tokens']}). "
            f"Unknown words include: {html.escape(unknown)}. Treat the prediction with caution.</div>",
            unsafe_allow_html=True,
        )

    left, right = st.columns([1, 1.2])
    with left:
        st.markdown(
            sentiment_banner(result["prediction"], result["confidence"]),
            unsafe_allow_html=True,
        )
        st.plotly_chart(probability_bar(result["probabilities"]), width="stretch")
    with right:
        st.subheader("What the model saw")
        st.write("Cleaned text")
        st.markdown(
            f'<div class="clean-box">{html.escape(result["clean"])}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Cleaning lower-cases the tweet, removes URLs and mentions, keeps hashtag words, "
            "drops stop-words except no/not/nor/against, and lemmatises the remaining words. "
            "Only the last 27 cleaned tokens are passed to the model."
        )
        if use_mean:
            st.caption("Metadata: training-mean values (scaled zeros).")
        else:
            st.caption(
                "Metadata used: "
                f"{int(followers):,} followers, {int(friends):,} friends, "
                f"{int(favourites):,} favourites, "
                f"{'verified' if verified else 'not verified'}, "
                f"{int(hashtags)} hashtag(s)."
            )

    st.subheader("Word-level explanation")
    st.markdown(
        _token_html(result["tokens"][-27:], result["occlusion"], result["prediction"]),
        unsafe_allow_html=True,
    )
    st.caption(
        "Darker colour means a larger effect. Words in the sentiment colour supported the "
        "prediction; grey words opposed it. Unknown words are shown in beige and are not occluded."
    )
    st.write(result["explanation"])
    if result["occlusion"]:
        st.plotly_chart(
            occlusion_bar(result["occlusion"], result["prediction"]),
            width="stretch",
        )
        st.caption(
            "Each score is the original predicted-class probability minus the probability after "
            "that word is masked. A positive score means the word supported the prediction."
        )
