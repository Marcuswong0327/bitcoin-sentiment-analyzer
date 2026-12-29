# Bitcoin sentiment app: preprocessing and inference notes

All artefacts are from the full production run (`models_v2_full`), downloaded from Google Drive. Do not import or run the whole of `fyp_full_pipeline.py` in the app: importing it executes the training pipeline and creates output directories. Copy the functions below instead. Line numbers refer to `fyp_full_pipeline.py`.

## 1. Text cleaning

Training used an equivalent vectorised version of `clean_one` and stored the result in a new `clean` column. It did not use the dataset's original `cleanText` column.

Source lines 156–161

```python
import nltk
for p in ['stopwords', 'wordnet', 'omw-1.4']: nltk.download(p, quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
STOP = set(stopwords.words('english')) - {'no', 'not', 'nor', 'against'}
wnl = WordNetLemmatizer()
```

Source lines 163–167

```python
def clean_one(t):
    t = str(t).lower()
    t = re.sub(r'http\S+|www\.\S+', ' ', t); t = re.sub(r'@\w+', ' ', t)
    t = t.replace('#', ' '); t = re.sub(r'[^a-z\s]', ' ', t)
    return ' '.join(wnl.lemmatize(w) for w in t.split() if len(w) > 1 and w not in STOP)
```

Steps:
1. Convert the input to a string and lowercase it.
2. Replace URLs matching `http\S+|www\.\S+` with a space.
3. Replace mentions matching `@\w+` with a space.
4. Replace `#` with a space, keeping the hashtag word.
5. Replace every character other than a–z and whitespace with a space. This removes digits, punctuation and emojis.
6. Split on whitespace. Remove single-letter words and NLTK English stopwords, but retain `no`, `not`, `nor` and `against`.
7. Lemmatise each remaining word with `WordNetLemmatizer().lemmatize(w)`, which defaults to noun lemmatisation. No stemming is used.

Stopword removal happens **before** lemmatisation. The app needs the NLTK resources `stopwords`, `wordnet` and `omw-1.4`. These already exist on the box under `/home/box/nltk_data`; a new deployment must download or bundle them.

Training retained only tweets with at least 3 cleaned words and removed duplicate cleaned tweets. The app should reject empty cleaned text and warn when fewer than 3 cleaned words remain.

Labels came from VADER applied to the original text after removing only URLs and mentions: compound ≥ 0.05 = Positive (2), ≤ −0.05 = Negative (0), otherwise Neutral (1). The model does not need VADER for inference.

## 2. Encoding to token sequences

`vocab_full.pkl` is a plain Python `dict[str, int]` built from cleaned training tweets, ordered by descending frequency. It contains 49,998 words with IDs 2–49,999; for example, `bitcoin` = 2, `btc` = 3 and `crypto` = 4.

- **0 = padding**
- **1 = out-of-vocabulary (UNK)**
- Embedding matrix: 50,000 × 100.

Source lines 229–232

```python
lens = np.array([len(t) for t in tr_tok]); MAXLEN = int(min(np.percentile(lens, 95), 60))
cnt = Counter(w for t in tr_tok for w in t)
vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(MAX_VOCAB - 2))}
VOCAB_SIZE = len(vocab) + 2
```

Source lines 233–238

```python
def encode(tokens_list):
    X = np.zeros((len(tokens_list), MAXLEN), dtype='int32')
    for r, t in enumerate(tokens_list):
        ids = [vocab.get(w, 1) for w in t][-MAXLEN:]
        if ids: X[r, -len(ids):] = ids
    return X
```

MAXLEN is 27, derived as the 95th percentile of cleaned training-tweet lengths. The encoder keeps the **last 27 tokens** and pads on the **left** with zeros (pre-padding and pre-truncation). It returns an `int32` array of shape `(batch, 27)`. The embedding layer uses `mask_zero=False`.

Word2Vec (gensim, 100 dimensions, window 5, min_count 3, 5 epochs) only initialised the embedding; training then fine-tuned it. The fine-tuned embedding is stored inside the Keras model. The separate Word2Vec file is therefore optional for prediction, but can support a similar-words feature. There are no Word2Vec `.npy` side files.

## 3. Metadata features

Selected exact lines from raw CSV loading:

```python
for c in ['user_followers', 'user_friends', 'user_favourites']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
bad = df[['user_followers', 'user_friends']].isna().any(axis=1)
df['user_favourites'] = df['user_favourites'].fillna(0)
df['user_verified'] = df['user_verified'].astype(str).str.upper().eq('TRUE').astype(int)
```

Hashtag count (source lines 117–118):

```python
df['hashtags']      = df['hashtags'].fillna('[]').astype(str)
df['n_hashtags']    = df['hashtags'].str.count(',') + df['hashtags'].str.strip().ne('[]').astype(int)
```

- If an uploaded dataset CSV contains the original `hashtags` column, count hashtags exactly as above. For a new single tweet, counting tokens with a pattern such as `re.findall(r'#\w+', text)` is an approximation, because training used the separate `hashtags` column.
- `user_verified` is 1 only if the string value, uppercased, equals `TRUE`; otherwise it is 0. In a form, map the checkbox directly to 1 or 0. Passing the integer 1 through the original string conversion would give 0.
- Missing `user_favourites` was filled with 0. Training dropped rows whose followers or friends value was missing or non-numeric. The app should require finite, non-negative counts.

Source lines 203–206

```python
META_COLS = ['user_followers', 'user_friends', 'user_favourites', 'user_verified', 'n_hashtags']
LOG_COLS  = ['user_followers', 'user_friends', 'user_favourites', 'n_hashtags']
M = df[META_COLS].astype(float).copy()
for c in LOG_COLS: M[c] = np.log1p(M[c])
```

```python
Mtr, Mva, Mte = [scaler.transform(M.iloc[i]).astype('float32') for i in (idx_tr, idx_va, idx_te)]
```

The scaler was fitted only on the training split (469,912 rows). For new data, call only `scaler.transform`, never refit, and cast the result to `float32`. Pass a pandas DataFrame with the five columns in the order shown, because the scaler stores feature names.

| Feature | Transform | Scaler mean (after transform) | Scaler scale | Raw value corresponding to the scaler mean |
|---|---|---:|---:|---:|
| user_followers | log1p | 5.810912 | 2.492220 | 332.923 |
| user_friends | log1p | 5.599727 | 1.926405 | 269.352 |
| user_favourites | log1p | 6.703474 | 2.657540 | 814.233 |
| user_verified | none | 0.009751 | 0.098263 | 0.010 |
| n_hashtags | log1p | 1.463245 | 0.720352 | 3.320 |

If the user does not supply metadata, the app can use 0 for the corresponding scaled feature, which is the training mean. The final column above is `expm1(mean)` for log-transformed features; it is not a median.

## 4. Model inputs and outputs

Use `model.predict([X, M], verbose=0)`:

1. `input_layer`: token IDs, `int32`, shape `(batch, 27)`.
2. `input_layer_1`: scaled metadata, `float32`, shape `(batch, 5)`.

A direct call with `{"input_layer": X, "input_layer_1": M}` gave identical probabilities in the smoke test.

Output: softmax probabilities of shape `(batch, 3)`, ordered **0 = Negative, 1 = Neutral, 2 = Positive**. The predicted class is the `argmax`.

The saved model is the single hybrid trained with seed 42. The other seed models were not saved, so live predictions do not reproduce the five-seed ensemble shown in the results dashboard.

## 5. Token occlusion

Source lines 598–612

```python
# Token occlusion (leave-one-word-out) over OCC_N test tweets -> which words drive each predicted class
inv_vocab = {i: w for w, i in vocab.items()}
occ_idx = np.random.default_rng(SEED + 2).choice(len(Xte), OCC_N, replace=False)
contrib = defaultdict(list)
for ii in occ_idx:
    x = Xte[ii]; pos = np.where(x > 1)[0]
    if len(pos) == 0: continue
    Xv = np.repeat(x[None], len(pos) + 1, 0)
    for r, pidx in enumerate(pos, start=1): Xv[r, pidx] = 0
    pr = HYB_MODEL.predict([Xv, np.repeat(Mte[ii:ii+1], len(Xv), 0)], batch_size=1024, verbose=0)
    c = int(pr[0].argmax())
    for r, pidx in enumerate(pos, start=1): contrib[(CLASSES[c], inv_vocab.get(int(x[pidx]), '?'))].append(float(pr[0, c] - pr[r, c]))
occ = pd.DataFrame([{'Predicted class': k[0], 'Token': k[1], 'Mean prob. drop when removed': np.mean(v), 'Occurrences': len(v)}
                    for k, v in contrib.items()])
min_occ = 1 if MODE == 'smoke' else 3
```

Each known token (ID > 1) is replaced **in place** by 0, one token at a time. Remaining tokens keep their positions, and metadata stays fixed. The score is the original probability of the originally predicted class minus the probability of that same class after masking. A positive score means the token supported the prediction; a negative score means masking it increased that probability.

The original analysis sampled 300 test tweets, averaged by predicted class and token, retained tokens occurring at least 3 times, and displayed the top 10 per class. Padding (0) and unknown tokens (1) were skipped.

## 6. Library versions and smoke test

The saved `.keras` file records **Keras 3.15.1**. Neither that file nor the pipeline records the TensorFlow version used in Colab. The model uses standard Keras layers and loaded successfully with **TensorFlow CPU 2.22.1 and Keras 3.15.1**. Keras 3.15.1 requires Python ≥ 3.11. Use Keras 3 to load it. The scaler stores **scikit-learn 1.6.1**.

TensorFlow 2.22.1 failed to import with NumPy 2.6.0 (`AttributeError` involving `_tf_api_names`). NumPy 2.5.5 works; pin NumPy accordingly.

Test environment: `/workspace/fyp/app_venv` (outside this assets folder).

- python: 3.13.5
- tensorflow-cpu: 2.22.1
- tensorflow: 2.22.1
- keras: 3.15.1
- gensim: 4.4.0
- scikit-learn: 1.6.1
- numpy: 2.5.5
- pandas: 3.1.2
- nltk: 3.10.4
- h5py: 3.14.0

Reproduce with `/workspace/fyp/app_venv/bin/python /workspace/fyp/app_assets/smoke_test.py`. Details, including token-level occlusion scores, are in `smoke_test_result.json`.

The first tweet below used 1,200 followers, 350 friends, 2,500 favourites, unverified account and 1 hashtag. The other two used training-mean metadata.

| Tweet | Negative | Neutral | Positive | Prediction |
|---|---:|---:|---:|---|
| @user This is an exciting chance to buy #Bitcoin! Prices look nice and the growth is worth watching https://example.com | 0.000364 | 0.000332 | 0.999304 | Positive |
| Bitcoin crash is terrible, this market is bad and I am worried about losing money | 0.997257 | 0.001624 | 0.001119 | Negative |
| Bitcoin blockchain transaction was recorded on Tuesday morning according to the report | 0.003032 | 0.980504 | 0.016464 | Neutral |
