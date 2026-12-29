# %% [markdown]
# # Parallel Hybrid NN (Conv1D ‖ LSTM ‖ GRU) for Bitcoin Sentiment — FULL production run (v2)
# Wong Shi Quan (24004617) · WIH3001 · Supervisor: Prof. Ts. Dr. Vimala a/p Balakrishnan
#
# Based on the original Colab notebook (Untitled2.ipynb, DEV run). Changes in v2:
# * MODE = 'full' uses the whole raw file (no 100k sample), 8 epochs + early stopping (patience 2), 4 tuning trials.
# * Word2Vec (gensim, 100-d) trained on the TRAINING split only and used to initialise the embedding of ALL deep models
#   (as before), plus an optional random-initialisation comparison for the hybrid.
# * 5 seeds (42, 7, 123, 2024, 31) for every deep model, the hybrid, and the classical models -> mean ± SD.
# * Soft-voting ensembles (per seed): Conv1D+LSTM+GRU and all-5-DL.
# * Paired bootstrap (1,000 resamples) on 5-seed-averaged probabilities.
# * Ablation (text-only / metadata-only / full / single branches) over all seeds; SHAP (metadata) + token occlusion.
# * Text mutual information computed on BINARY term presence (discrete) — the v1 notebook passed TF-IDF floats with
#   discrete_features=True, which inflates MI.
# * Resumable: every finished run is saved, so re-running the notebook after a disconnect skips finished work.
# * Outputs: bitcoin_sentiment/results_v2_full/{tables,figures,preds} and bitcoin_sentiment/models_v2_full.
# Runtime ≈ 3.5–4.5 h on a T4, ≈ 2–2.5 h on an A100 (Runtime > Change runtime type > GPU).

# %%
# !pip -q install gensim vaderSentiment shap nltk pyarrow   # (uncommented automatically in the Colab notebook)

# %%
import os, re, time, json, random, pickle, warnings, ast, sys
from itertools import chain
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import matplotlib; matplotlib.use(os.environ.get('MPLBACKEND', matplotlib.get_backend()))
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
                             average_precision_score, confusion_matrix, classification_report, cohen_kappa_score)
warnings.filterwarnings('ignore')

# ---------------- CONFIG (the only place you need to edit) ----------------
MODE = os.environ.get('FYP_MODE', 'full')      # 'full' = production run in Colab; 'smoke' = tiny box test
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    from google.colab import drive; drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/bitcoin_sentiment'
    RAW  = '/content/drive/MyDrive/bitcoin_tweets1000000.csv'
else:
    BASE = os.environ.get('FYP_BASE', '/workspace/fyp/run')
    RAW  = os.environ.get('FYP_RAW', '/workspace/fyp/drive/processed/prepared_dev.parquet')

SEEDS = [42, 7, 123, 2024, 31]
if MODE == 'full':
    SAMPLE_N, EPOCHS, TUNE_TRIALS, CLASSICAL_CAP = None, 8, 4, 250_000
    ABL_SEEDS, BG_N, EXP_N, OCC_N, N_BOOT = SEEDS, 50, 100, 300, 1000
    RUN_RANDOM_INIT = True
elif MODE == 'dev77k':   # box CPU run on the same 100k-sample / 77,144-tweet data as v1, but full training settings
    SAMPLE_N, EPOCHS, TUNE_TRIALS, CLASSICAL_CAP = None, 8, 4, 250_000
    ABL_SEEDS, BG_N, EXP_N, OCC_N, N_BOOT = SEEDS, 30, 60, 300, 1000
    RUN_RANDOM_INIT = True
else:   # smoke test on CPU: same code path, tiny budget
    SAMPLE_N, EPOCHS, TUNE_TRIALS, CLASSICAL_CAP = int(os.environ.get('FYP_SAMPLE', 20_000)), 2, 1, 20_000
    SEEDS = SEEDS[:int(os.environ.get('FYP_NSEEDS', 2))]
    ABL_SEEDS, BG_N, EXP_N, OCC_N, N_BOOT = SEEDS[:1], 10, 10, 20, 200
    RUN_RANDOM_INIT = True
EMB_DIM, MAX_VOCAB, BATCH, SEED = 100, 50_000, 512, 42
TAG = MODE
OUT = f'{BASE}/results_v2_{TAG}'
FIG, TAB, PRED, MODELS = f'{OUT}/figures', f'{OUT}/tables', f'{OUT}/preds', f'{BASE}/models_v2_{TAG}'
for d in [FIG, TAB, PRED, MODELS]: os.makedirs(d, exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)
set_seed(SEED)
sns.set_theme(style='whitegrid', context='talk')
PALETTE = {'navy': '#0B2A5B', 'red': '#C8102E', 'yellow': '#F2B705', 'teal': '#2A9D8F', 'grey': '#8D99AE'}

def savefig(name):
    plt.tight_layout(); plt.savefig(f'{FIG}/{name}.png', dpi=200, bbox_inches='tight')
    if IN_COLAB: plt.show()
    plt.close('all')
def save_table(t, name, index=True):
    t.to_csv(f'{TAB}/{name}.csv', index=index); return t
T_START = time.time()
def log(*a): print(f'[{(time.time()-T_START)/60:6.1f} min]', *a, flush=True)
log('MODE', MODE, '| GPU:', tf.config.list_physical_devices('GPU'))

# %% [markdown]
# ## 1 · Data Understanding & EDA

# %%
if RAW.endswith('.parquet'):
    df = pd.read_parquet(RAW)
    df = df[[c for c in ['text','hashtags','n_hashtags','date','user_followers','user_friends','user_favourites',
                         'user_verified','is_retweet','cleanText','Polarity Score','sentiment'] if c in df]]
    log('Loaded parquet (smoke source):', df.shape)
    RAW_IS_CSV = False
else:
    df = pd.read_csv(RAW, encoding='utf-8', encoding_errors='replace', low_memory=False)
    log('Raw shape:', df.shape)
    RAW_IS_CSV = True
n_raw_file = len(df)

if RAW_IS_CSV:
    for c in ['user_followers', 'user_friends', 'user_favourites']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    bad = df[['user_followers', 'user_friends']].isna().any(axis=1)
    log(f'Malformed rows: {bad.sum():,} -> dropped')
    n_malformed = int(bad.sum()); df = df[~bad].copy()
    df['user_favourites'] = df['user_favourites'].fillna(0)
    def parse_date(s):
        n = pd.to_numeric(s, errors='coerce')
        d = pd.to_datetime(n, unit='D', origin='1899-12-30', errors='coerce')
        return d.fillna(pd.to_datetime(s.where(n.isna()), errors='coerce'))
    df['date'] = parse_date(df['date'])
    df['user_verified'] = df['user_verified'].astype(str).str.upper().eq('TRUE').astype(int)
    df['is_retweet']    = df['is_retweet'].astype(str).str.upper().eq('TRUE').astype(int)
    df['hashtags']      = df['hashtags'].fillna('[]').astype(str)
    df['n_hashtags']    = df['hashtags'].str.count(',') + df['hashtags'].str.strip().ne('[]').astype(int)
    quality = pd.DataFrame({'missing': df.isna().sum(), 'missing_%': (df.isna().mean()*100).round(2)})
    save_table(quality, 'tbl_data_quality')
    dup = pd.DataFrame({'check': ['Raw rows in file', 'Malformed rows dropped', 'Duplicate raw text', 'Duplicate cleanText'],
                        'value': [n_raw_file, n_malformed, int(df['text'].duplicated().sum()), int(df['cleanText'].duplicated().sum())]})
    save_table(dup, 'tbl_raw_overview', index=False)
    # EDA figures (full raw file)
    n_words = df['text'].fillna('').str.split().str.len()
    plt.figure(figsize=(9, 5)); sns.histplot(n_words.clip(upper=60), bins=60, color=PALETTE['navy'])
    plt.title('Words per tweet (raw)'); plt.xlabel('words'); savefig('fig_eda_tweet_length')
    meta = ['user_followers', 'user_friends', 'user_favourites']
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for a, c in zip(ax, meta): sns.histplot(np.log1p(df[c]), bins=50, ax=a, color=PALETTE['navy']); a.set_title(f'log1p({c})')
    savefig('fig_eda_metadata')
    tags = Counter()
    for h in df['hashtags'].sample(min(100_000, len(df)), random_state=SEED):
        try: tags.update([t.lower() for t in ast.literal_eval(h)])
        except Exception: pass
    top = pd.DataFrame(tags.most_common(15), columns=['hashtag', 'count'])
    plt.figure(figsize=(9, 6)); sns.barplot(data=top, y='hashtag', x='count', color=PALETTE['navy'])
    plt.title('Top 15 hashtags (100k-tweet sample)'); savefig('fig_eda_hashtags')
    save_table(top, 'tbl_top_hashtags', index=False)
    df.dropna(subset=['date']).set_index('date').resample('D').size().plot(figsize=(13, 4), color=PALETTE['navy'], title='Tweets per day')
    savefig('fig_eda_timeline')
else:
    n_malformed = 0

KEEP = ['text','hashtags','n_hashtags','date','user_followers','user_friends','user_favourites',
        'user_verified','is_retweet','cleanText','Polarity Score','sentiment']
df = df[KEEP]
if SAMPLE_N: df = df.sample(min(SAMPLE_N, len(df)), random_state=SEED)
df = df.reset_index(drop=True)
log('Working dataset:', df.shape)

# %% [markdown]
# ## 2 · Data Preparation (RO1): cleaning, VADER labels, split

# %%
import nltk
for p in ['stopwords', 'wordnet', 'omw-1.4']: nltk.download(p, quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
STOP = set(stopwords.words('english')) - {'no', 'not', 'nor', 'against'}
wnl = WordNetLemmatizer()

def clean_one(t):
    t = str(t).lower()
    t = re.sub(r'http\S+|www\.\S+', ' ', t); t = re.sub(r'@\w+', ' ', t)
    t = t.replace('#', ' '); t = re.sub(r'[^a-z\s]', ' ', t)
    return ' '.join(wnl.lemmatize(w) for w in t.split() if len(w) > 1 and w not in STOP)

n_in = len(df)
s = df['text'].fillna('').str.lower()
s = (s.str.replace(r'http\S+|www\.\S+', ' ', regex=True).str.replace(r'@\w+', ' ', regex=True)
       .str.replace('#', ' ', regex=False).str.replace(r'[^a-z\s]', ' ', regex=True))
toks = s.str.split()
lem = {w: wnl.lemmatize(w) for w in set(chain.from_iterable(toks))}
df['clean'] = toks.map(lambda ts: ' '.join(lem[w] for w in ts if len(w) > 1 and w not in STOP))
df = df[df['clean'].str.split().str.len() >= 3]; n_len = len(df)
df = df.drop_duplicates(subset='clean').reset_index(drop=True); n_dup = len(df)
plog = pd.DataFrame({'step': ['Raw rows in file', 'After malformed-row removal' + (' (+ sample)' if SAMPLE_N else ''),
                              'Keep tweets with >= 3 words', 'Remove duplicate cleaned tweets'],
                     'rows': [n_raw_file, n_in, n_len, n_dup]})
log(plog); save_table(plog, 'tbl_preprocessing_log', index=False)

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
vt = df['text'].fillna('').str.replace(r'http\S+|www\.\S+', ' ', regex=True).str.replace(r'@\w+', ' ', regex=True)
df['vader'] = [sia.polarity_scores(t)['compound'] for t in vt]
df['label'] = np.select([df['vader'] >= 0.05, df['vader'] <= -0.05], [2, 0], default=1)
CLASSES = ['Negative', 'Neutral', 'Positive']
dist = df['label'].map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES).rename('count').to_frame()
dist['%'] = (dist['count'] / len(df) * 100).round(1)
save_table(dist, 'tbl_label_distribution'); log(dist)
plt.figure(figsize=(8, 5))
ax = sns.barplot(x=dist.index, y=dist['count'], palette=[PALETTE['red'], PALETTE['grey'], PALETTE['teal']])
for i, (c, p) in enumerate(zip(dist['count'], dist['%'])): ax.text(i, c, f'{c:,}\n({p}%)', ha='center', va='bottom', fontsize=13)
ax.set_ylim(0, dist['count'].max() * 1.2); plt.title('VADER label distribution'); plt.xlabel(''); savefig('fig_label_distribution')
ds = pd.to_numeric(df['sentiment'], errors='coerce'); valid = ds.notna()
kappa = cohen_kappa_score(ds[valid].astype(int), (df.loc[valid, 'label'] == 2).astype(int))
save_table(pd.DataFrame({'metric': ["Cohen's kappa (VADER Positive vs dataset binary sentiment)"], 'value': [kappa]}), 'tbl_label_agreement', index=False)
save_table(pd.crosstab(df['label'].map(dict(enumerate(CLASSES))), df['sentiment']), 'tbl_label_crosstab')
log(f'kappa={kappa:.3f}')
df.to_parquet(f'{OUT}/prepared_{TAG}.parquet', index=False)

META_COLS = ['user_followers', 'user_friends', 'user_favourites', 'user_verified', 'n_hashtags']
LOG_COLS  = ['user_followers', 'user_friends', 'user_favourites', 'n_hashtags']
M = df[META_COLS].astype(float).copy()
for c in LOG_COLS: M[c] = np.log1p(M[c])
y = df['label'].values.astype(int)
idx = np.arange(len(df))
idx_tmp, idx_te = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
idx_tr, idx_va  = train_test_split(idx_tmp, test_size=0.125, stratify=y[idx_tmp], random_state=SEED)
scaler = StandardScaler().fit(M.iloc[idx_tr])
Mtr, Mva, Mte = [scaler.transform(M.iloc[i]).astype('float32') for i in (idx_tr, idx_va, idx_te)]
ytr, yva, yte = y[idx_tr], y[idx_va], y[idx_te]
split = pd.DataFrame({'rows': [len(ytr), len(yva), len(yte)]}, index=['Train 70%', 'Validation 10%', 'Test 20%'])
for k, c in enumerate(CLASSES): split[c + ' %'] = [round((v == k).mean()*100, 1) for v in (ytr, yva, yte)]
save_table(split, 'tbl_split'); log(split)
CW = {k: len(ytr) / (3 * (ytr == k).sum()) for k in range(3)}
np.save(f'{PRED}/y_test.npy', yte)

# %% [markdown]
# ## 3 · Text features: vocabulary, Word2Vec (train split only), mutual information (RQ1)

# %%
from gensim.models import Word2Vec
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_extraction.text import CountVectorizer
tok = df['clean'].str.split().tolist()
tr_tok = [tok[i] for i in idx_tr]
lens = np.array([len(t) for t in tr_tok]); MAXLEN = int(min(np.percentile(lens, 95), 60))
cnt = Counter(w for t in tr_tok for w in t)
vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(MAX_VOCAB - 2))}
VOCAB_SIZE = len(vocab) + 2
def encode(tokens_list):
    X = np.zeros((len(tokens_list), MAXLEN), dtype='int32')
    for r, t in enumerate(tokens_list):
        ids = [vocab.get(w, 1) for w in t][-MAXLEN:]
        if ids: X[r, -len(ids):] = ids
    return X
Xtr, Xva, Xte = encode(tr_tok), encode([tok[i] for i in idx_va]), encode([tok[i] for i in idx_te])

t0 = time.time()
w2v = Word2Vec(sentences=tr_tok, vector_size=EMB_DIM, window=5, min_count=3, workers=os.cpu_count(), epochs=5, seed=SEED)
w2v_time = time.time() - t0
rng = np.random.default_rng(SEED)
EMB_RANDOM = rng.normal(0, 0.05, (VOCAB_SIZE, EMB_DIM)).astype('float32'); EMB_RANDOM[0] = 0
EMB_MATRIX = EMB_RANDOM.copy(); covered = 0
for w, i in vocab.items():
    if w in w2v.wv: EMB_MATRIX[i] = w2v.wv[w]; covered += 1
probe = [w for w in ['moon', 'dump', 'bullish', 'scam', 'hodl'] if w in w2v.wv]
w2v_info = pd.DataFrame({'item': ['Training tweets (train split only)', 'Word2Vec vocabulary (min_count=3)', 'Model vocabulary (incl. PAD/UNK)',
                                  'Vocabulary covered by Word2Vec', 'MAXLEN (95th pct of train length)', 'Vector size', 'Window', 'Epochs', 'Train time (s)'],
                         'value': [len(tr_tok), len(w2v.wv), VOCAB_SIZE, covered, MAXLEN, EMB_DIM, 5, 5, round(w2v_time, 1)]})
save_table(w2v_info, 'tbl_word2vec', index=False)
save_table(pd.DataFrame({w: [x for x, _ in w2v.wv.most_similar(w, topn=5)] for w in probe}), 'tbl_word2vec_neighbours')
w2v.save(f'{MODELS}/word2vec_{TAG}.model')
log(w2v_info)

def avg_w2v(X, chunk=20_000):
    out = np.zeros((len(X), EMB_DIM), dtype='float32')
    for s0 in range(0, len(X), chunk):
        ids = X[s0:s0+chunk]; m = (ids > 0)[..., None]
        out[s0:s0+chunk] = (EMB_MATRIX[ids] * m).sum(1) / np.maximum(m.sum(1), 1)
    return out

n = min(100_000, len(Mtr))
mi = pd.Series(mutual_info_classif(Mtr[:n], ytr[:n], random_state=SEED), index=META_COLS).sort_values()
save_table(mi.to_frame('mutual_information'), 'tbl_mutual_information')
n_mi = min(100_000, len(idx_tr))
cv = CountVectorizer(max_features=3000, ngram_range=(1, 2), min_df=10, binary=True)
Xb = cv.fit_transform(df['clean'].iloc[idx_tr[:n_mi]])
mi_text = pd.Series(mutual_info_classif(Xb, ytr[:n_mi], discrete_features=True, random_state=SEED), index=cv.get_feature_names_out())
top_terms = mi_text.nlargest(20).sort_values()
save_table(mi_text.nlargest(50).to_frame('mutual_information'), 'tbl_mi_text_terms')
fig, ax = plt.subplots(1, 2, figsize=(17, 7))
mi.plot.barh(ax=ax[0], color=PALETTE['navy']); ax[0].set_title('Metadata: MI with label'); ax[0].set_xlabel('mutual information (nats)')
top_terms.plot.barh(ax=ax[1], color=PALETTE['teal']); ax[1].set_title('Top 20 text n-grams: MI with label'); ax[1].set_xlabel('mutual information (nats)')
savefig('fig_mutual_information')
mi_cmp = pd.DataFrame({'Feature group': ['Best metadata feature', 'Best text n-gram'],
                       'Feature': [mi.idxmax(), top_terms.idxmax()], 'MI': [mi.max(), top_terms.max()]})
save_table(mi_cmp, 'tbl_mi_summary', index=False); log(mi_cmp)

# %% [markdown]
# ## 4 · Modelling (RO2): evaluation helpers, resumable run store

# %%
METRICS = ['Accuracy', 'Macro-F1', 'Precision', 'Recall', 'ROC-AUC', 'PR-AUC']
def evaluate(y_true, proba):
    pred = proba.argmax(1); y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return {'Accuracy': accuracy_score(y_true, pred), 'Macro-F1': f1_score(y_true, pred, average='macro'),
            'Precision': precision_score(y_true, pred, average='macro', zero_division=0),
            'Recall': recall_score(y_true, pred, average='macro', zero_division=0),
            'ROC-AUC': roc_auc_score(y_true, proba, multi_class='ovr', average='macro'),
            'PR-AUC': average_precision_score(y_bin, proba, average='macro')}

def paired_bootstrap(y_true, proba_a, proba_b, n_boot=N_BOOT, seed=SEED):
    r = np.random.default_rng(seed); pa, pb = proba_a.argmax(1), proba_b.argmax(1); d = []
    for _ in range(n_boot):
        b = r.integers(0, len(y_true), len(y_true))
        d.append(f1_score(y_true[b], pa[b], average='macro') - f1_score(y_true[b], pb[b], average='macro'))
    d = np.array(d); lo, hi = np.percentile(d, [2.5, 97.5])
    return {'mean_diff': d.mean(), 'CI95_low': lo, 'CI95_high': hi, 'p_approx': min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))}

RUNS_CSV = f'{TAB}/tbl_all_runs.csv'
runs = pd.read_csv(RUNS_CSV).to_dict('records') if os.path.exists(RUNS_CSV) else []
def done(key): return os.path.exists(f'{PRED}/{key}.npy')
def record(key, row, proba):
    np.save(f'{PRED}/{key}.npy', proba.astype('float32'))
    runs[:] = [r for r in runs if r.get('key') != key] + [{'key': key, **row}]
    pd.DataFrame(runs).to_csv(RUNS_CSV, index=False)
def load(key): return np.load(f'{PRED}/{key}.npy')
def slug(s): return re.sub(r'[^a-z0-9]+', '_', s.lower()).strip('_')

# %%
# ---------- 4.1 Classical baselines (features: mean Word2Vec vector + 5 scaled metadata), 5 seeds ----------
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
Ftr, Fva, Fte = [np.c_[avg_w2v(X), M_] for X, M_ in ((Xtr, Mtr), (Xva, Mva), (Xte, Mte))]
classical = {
  'Logistic Regression': (LogisticRegression(max_iter=300, class_weight='balanced'), {'C': [0.1, 1, 10]}),
  'Linear SVM': (CalibratedClassifierCV(LinearSVC(class_weight='balanced', dual=False), cv=3), {'estimator__C': [0.1, 1]}),
  'Random Forest': (RandomForestClassifier(n_estimators=150, class_weight='balanced_subsample', n_jobs=-1, random_state=SEED),
                    {'max_depth': [12, 20], 'min_samples_leaf': [3, 10]}),
}
tune_rows = []
tune_idx = np.random.default_rng(SEED).choice(len(Ftr), min(30_000, len(Ftr)), replace=False)
for name, (est, grid) in classical.items():
    size = int(np.prod([len(v) for v in grid.values()]))
    search = RandomizedSearchCV(est, grid, n_iter=min(TUNE_TRIALS + 1, size), cv=3, scoring='f1_macro', random_state=SEED, n_jobs=1)
    search.fit(Ftr[tune_idx], ytr[tune_idx])
    tune_rows.append({'Model': name, 'best_params': str(search.best_params_), 'cv Macro-F1': search.best_score_})
    for seed in SEEDS:
        key = f'{slug(name)}__s{seed}'
        if done(key): continue
        sub = np.random.default_rng(seed).choice(len(Ftr), min(CLASSICAL_CAP, len(Ftr)), replace=False)
        best = search.best_estimator_
        if name == 'Random Forest': best.set_params(random_state=seed)
        t0 = time.time(); best.fit(Ftr[sub], ytr[sub]); tt = time.time() - t0
        proba = best.predict_proba(Fte)
        record(key, {'Model': name, 'Seed': seed, 'Type': 'Classical', 'Embedding': 'Word2Vec (mean)', **evaluate(yte, proba),
                     'Train time (s)': tt, 'Epochs': np.nan, 'Params': np.nan}, proba)
        log(name, seed, round(runs[-1]['Macro-F1'], 4))

# %%
# ---------- 4.2 Deep-learning model factory (same as v1; Word2Vec-initialised, fine-tuned embedding) ----------
ARCHS = ['conv1d', 'lstm', 'gru', 'bilstm_conv1d', 'hybrid']
DISPLAY = {'conv1d': 'Conv1D', 'lstm': 'LSTM', 'gru': 'GRU', 'bilstm_conv1d': 'Bi-LSTM + Conv1D', 'hybrid': 'Parallel Hybrid NN (proposed)'}
HYB = DISPLAY['hybrid']
def make_model(arch, p, use_text=True, use_meta=True, emb_init=None):
    L = tf.keras.layers; u, d = p['units'], p['dropout']
    emb  = L.Embedding(VOCAB_SIZE, EMB_DIM, trainable=True, name='emb')
    conv = L.Conv1D(u, 3, activation='relu'); gmp = L.GlobalMaxPooling1D()
    lstm, gru = L.LSTM(u), L.GRU(u)
    bil  = L.Bidirectional(L.LSTM(u, return_sequences=True))
    mlp  = L.Dense(16, activation='relu')
    drop, head = L.Dropout(d), L.Dense(3, activation='softmax')
    def encode_text(e):
        if arch == 'conv1d': return gmp(conv(e))
        if arch == 'lstm':   return lstm(e)
        if arch == 'gru':    return gru(e)
        if arch == 'bilstm_conv1d': return gmp(conv(bil(e)))
        if arch == 'hybrid': return L.concatenate([gmp(conv(e)), lstm(e), gru(e)])
    ins, feats = [], []
    if use_text:
        tx = L.Input((MAXLEN,), dtype='int32'); ins.append(tx); feats.append(encode_text(emb(tx)))
    if use_meta:
        mt = L.Input((len(META_COLS),)); ins.append(mt); feats.append(mlp(mt))
    x = feats[0] if len(feats) == 1 else L.concatenate(feats)
    model = tf.keras.Model(ins, head(drop(x)))
    if use_text: model.get_layer('emb').set_weights([EMB_MATRIX if emb_init is None else emb_init])
    model.compile(optimizer=tf.keras.optimizers.Adam(p['lr']), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
def feed(T, Mx, use_text=True, use_meta=True): return ([T] if use_text else []) + ([Mx] if use_meta else [])
def train_dl(arch, p, seed, epochs, use_text=True, use_meta=True, emb_init=None, verbose=0):
    tf.keras.backend.clear_session(); set_seed(seed)
    model = make_model(arch, p, use_text, use_meta, emb_init)
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
    t0 = time.time()
    hist = model.fit(feed(Xtr, Mtr, use_text, use_meta), ytr, validation_data=(feed(Xva, Mva, use_text, use_meta), yva),
                     epochs=epochs, batch_size=BATCH, class_weight=CW, callbacks=[es], verbose=verbose)
    return model, time.time() - t0, hist.history

# %%
# ---------- 4.3 Tuning (validation Macro-F1) + 5-seed training of all DL models ----------
PARAM_GRID = [{'units': 64, 'dropout': 0.3, 'lr': 1e-3}, {'units': 128, 'dropout': 0.3, 'lr': 1e-3},
              {'units': 64, 'dropout': 0.5, 'lr': 5e-4}, {'units': 128, 'dropout': 0.5, 'lr': 5e-4}]
BP_JSON = f'{TAB}/best_params.json'
BEST_PARAMS = json.load(open(BP_JSON)) if os.path.exists(BP_JSON) else {}
HIST_JSON = f'{TAB}/histories.json'
HISTORIES = json.load(open(HIST_JSON)) if os.path.exists(HIST_JSON) else {}
rng_tune = random.Random(SEED)
dl_tune_rows = []
for arch in ARCHS:
    name = DISPLAY[arch]
    candidates = rng_tune.sample(PARAM_GRID, min(TUNE_TRIALS, len(PARAM_GRID)))
    if arch not in BEST_PARAMS:
        best_f1, best_p = -1.0, None
        for p in candidates:
            m, _, _ = train_dl(arch, p, seed=SEED, epochs=max(2, EPOCHS // 2))
            vf = f1_score(yva, m.predict(feed(Xva, Mva), batch_size=BATCH, verbose=0).argmax(1), average='macro')
            dl_tune_rows.append({'Model': name, 'params': str(p), 'val Macro-F1': vf}); log('tune', name, p, round(vf, 4))
            if vf > best_f1: best_f1, best_p = vf, p
        BEST_PARAMS[arch] = best_p; json.dump(BEST_PARAMS, open(BP_JSON, 'w'))
        pd.DataFrame(dl_tune_rows).to_csv(f'{TAB}/tbl_dl_tuning_trials_{arch}.csv', index=False)
    for seed in SEEDS:
        key = f'{arch}__w2v__s{seed}'
        if done(key): continue
        model, tt, hist = train_dl(arch, BEST_PARAMS[arch], seed=seed, epochs=EPOCHS)
        proba = model.predict(feed(Xte, Mte), batch_size=BATCH, verbose=0)
        np.save(f'{PRED}/{key}__val.npy', model.predict(feed(Xva, Mva), batch_size=BATCH, verbose=0).astype('float32'))
        record(key, {'Model': name, 'Seed': seed, 'Type': 'Deep Learning', 'Embedding': 'Word2Vec init', **evaluate(yte, proba),
                     'Train time (s)': tt, 'Epochs': len(hist['loss']), 'Params': model.count_params()}, proba)
        HISTORIES[f'{name}|{seed}'] = {k: [float(v) for v in vals] for k, vals in hist.items()}; json.dump(HISTORIES, open(HIST_JSON, 'w'))
        if arch == 'hybrid' and seed == SEEDS[0]: model.save(f'{MODELS}/hybrid_w2v_s{seed}_{TAG}.keras')
        log(name, seed, 'Macro-F1', round(runs[-1]['Macro-F1'], 4), f'{tt:.0f}s', len(hist['loss']), 'epochs')
save_table(pd.DataFrame(tune_rows + [{'Model': DISPLAY[a], 'best_params': str(BEST_PARAMS[a])} for a in ARCHS]), 'tbl_hyperparameters', index=False)

# %%
# ---------- 4.4 Random-initialisation comparison for the hybrid (is Word2Vec helping?) ----------
if RUN_RANDOM_INIT:
    for seed in SEEDS:
        key = f'hybrid__random__s{seed}'
        if done(key): continue
        model, tt, hist = train_dl('hybrid', BEST_PARAMS['hybrid'], seed=seed, epochs=EPOCHS, emb_init=EMB_RANDOM)
        proba = model.predict(feed(Xte, Mte), batch_size=BATCH, verbose=0)
        record(key, {'Model': HYB + ' [random init]', 'Seed': seed, 'Type': 'Deep Learning (comparison)', 'Embedding': 'Random init',
                     **evaluate(yte, proba), 'Train time (s)': tt, 'Epochs': len(hist['loss']), 'Params': model.count_params()}, proba)
        log('random-init hybrid', seed, round(runs[-1]['Macro-F1'], 4))

# %%
# ---------- 4.5 Soft-voting ensembles (per seed) ----------
ENSEMBLES = {'Ensemble: Conv1D+LSTM+GRU (soft vote)': ['conv1d', 'lstm', 'gru'],
             'Ensemble: all 5 DL models (soft vote)': ARCHS}
for ename, members in ENSEMBLES.items():
    for seed in SEEDS:
        key = f'{slug(ename)}__s{seed}'
        proba = np.mean([load(f'{a}__w2v__s{seed}') for a in members], axis=0)
        record(key, {'Model': ename, 'Seed': seed, 'Type': 'Ensemble', 'Embedding': 'Word2Vec init', **evaluate(yte, proba),
                     'Train time (s)': np.nan, 'Epochs': np.nan, 'Params': np.nan}, proba)

# %% [markdown]
# ## 5 · Evaluation (RQ2): mean ± SD table, significance, figures

# %%
res = pd.DataFrame(runs)
ORDER_TYPE = {'Classical': 0, 'Deep Learning': 1, 'Ensemble': 2, 'Deep Learning (comparison)': 3}
agg = res.groupby(['Type', 'Model'])[METRICS + ['Train time (s)', 'Epochs']].agg(['mean', 'std', 'count'])
summ = pd.DataFrame(index=agg.index)
for m in METRICS + ['Train time (s)', 'Epochs']:
    summ[m + ' mean'] = agg[(m, 'mean')]; summ[m + ' sd'] = agg[(m, 'std')].fillna(0)
summ['n_seeds'] = agg[('Accuracy', 'count')]
summ = summ.reset_index().sort_values('Macro-F1 mean', ascending=False)
save_table(summ, 'tbl_model_benchmark_mean_sd', index=False)
pretty = summ[['Type', 'Model', 'n_seeds']].copy()
for m in METRICS: pretty[m] = summ[m + ' mean'].map('{:.4f}'.format) + ' ± ' + summ[m + ' sd'].map('{:.4f}'.format)
pretty['Train time (s)'] = summ['Train time (s) mean'].round(1)
save_table(pretty, 'tbl_model_benchmark_pretty', index=False); log('\n' + pretty.to_string())

# Seed-averaged probabilities per model -> paired bootstrap (hybrid vs each)
AVG = {}
for mname, g in res.groupby('Model'): AVG[mname] = np.mean([load(k) for k in g['key']], axis=0)
avg_rows = [{'Model': k, **evaluate(yte, v)} for k, v in AVG.items()]
save_table(pd.DataFrame(avg_rows).sort_values('Macro-F1', ascending=False), 'tbl_seed_averaged_probability_metrics', index=False)
boot = []
for mname, pr in AVG.items():
    if mname == HYB: continue
    b = paired_bootstrap(yte, AVG[HYB], pr)
    boot.append({'Comparison': f'{HYB} vs {mname}', **b, 'Significant (p<0.05)': b['CI95_low'] > 0 or b['CI95_high'] < 0})
boot_df = pd.DataFrame(boot).sort_values('mean_diff'); save_table(boot_df, 'tbl_paired_bootstrap', index=False); log('\n' + boot_df.to_string())
# Seed-level test: hybrid vs each DL model, paired by seed (Wilcoxon needs >=5 pairs)
from scipy.stats import wilcoxon, ttest_rel
seed_rows = []
hy = res[res.Model == HYB].set_index('Seed')['Macro-F1']
for mname, g in res[res.Type.isin(['Deep Learning', 'Ensemble'])].groupby('Model'):
    if mname == HYB: continue
    o = g.set_index('Seed')['Macro-F1'].reindex(hy.index)
    if o.notna().sum() >= 2:
        t = ttest_rel(hy, o)
        seed_rows.append({'Comparison': f'{HYB} vs {mname}', 'mean diff (Macro-F1)': (hy - o).mean(),
                          'hybrid wins (seeds)': int((hy > o).sum()), 'paired t p-value': t.pvalue})
save_table(pd.DataFrame(seed_rows), 'tbl_seed_paired_test', index=False)

# %%
# ---------- Figures: benchmark with error bars, confusion matrices, learning curves ----------
main = summ[summ.Type.isin(['Classical', 'Deep Learning', 'Ensemble'])].sort_values('Macro-F1 mean')
colors = [PALETTE['yellow'] if m == HYB else PALETTE['teal'] if t == 'Ensemble' else PALETTE['navy'] if t == 'Deep Learning' else PALETTE['grey']
          for m, t in zip(main.Model, main.Type)]
fig, ax = plt.subplots(1, 2, figsize=(20, 8), sharey=True)
for a, m in zip(ax, ['Macro-F1', 'ROC-AUC']):
    a.barh(main.Model, main[m + ' mean'], xerr=main[m + ' sd'], color=colors, capsize=5, edgecolor='black', linewidth=0.5)
    for i, (v, s_) in enumerate(zip(main[m + ' mean'], main[m + ' sd'])): a.text(v + s_ + 0.005, i, f'{v:.3f}', va='center', fontsize=13)
    a.set_xlim(max(0.0, np.floor((main[m + ' mean'] - main[m + ' sd']).min() * 20) / 20 - 0.05), 1.0); a.set_title(f'{m} (mean ± SD over {len(SEEDS)} seeds)')
savefig('fig_model_benchmark_errorbars')

def cm_plot(proba, title, name):
    cm = confusion_matrix(yte, proba.argmax(1), normalize='true')
    plt.figure(figsize=(7.5, 6)); sns.heatmap(cm, annot=True, fmt='.1%', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES, cbar=False,
                                              annot_kws={'size': 16})
    plt.xlabel('Predicted'); plt.ylabel('Actual'); plt.title(title); savefig(name)
cm_plot(AVG[HYB], f'Parallel Hybrid NN — confusion matrix\n(seed-averaged probabilities, n={len(yte):,})', 'fig_confusion_matrix_hybrid')
best_ens = max(ENSEMBLES, key=lambda e: summ.set_index('Model').loc[e, 'Macro-F1 mean'])
cm_plot(AVG[best_ens], f'{best_ens}\n(seed-averaged)', 'fig_confusion_matrix_best_ensemble')
rep = classification_report(yte, AVG[HYB].argmax(1), target_names=CLASSES, digits=4, output_dict=True)
save_table(pd.DataFrame(rep).T, 'tbl_classification_report_hybrid')

fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
for nm, col in [(DISPLAY['bilstm_conv1d'], PALETTE['red']), (HYB, PALETTE['navy']), (DISPLAY['gru'], PALETTE['teal'])]:
    h = HISTORIES.get(f'{nm}|{SEEDS[0]}')
    if not h: continue
    ep = np.arange(1, len(h['loss']) + 1)
    ax[0].plot(ep, h['loss'], color=col, label=f'{nm} train'); ax[0].plot(ep, h['val_loss'], '--', color=col, label=f'{nm} val')
    ax[1].plot(ep, h['accuracy'], color=col); ax[1].plot(ep, h['val_accuracy'], '--', color=col)
ax[0].set_title('Loss'); ax[1].set_title('Accuracy'); ax[0].set_xlabel('epoch'); ax[1].set_xlabel('epoch')
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=12, bbox_to_anchor=(0.5, -0.12))
savefig('fig_learning_curves')

# %% [markdown]
# ## 6 · Ablation (RQ1/RQ3) over seeds

# %%
ablation_configs = [('Metadata-Only', 'hybrid', False, True), ('Text-Only (Parallel Hybrid)', 'hybrid', True, False),
                    ('Full Multi-Modal (Proposed)', 'hybrid', True, True), ('Conv1D-Only + Meta', 'conv1d', True, True),
                    ('LSTM-Only + Meta', 'lstm', True, True), ('GRU-Only + Meta', 'gru', True, True)]
hp = BEST_PARAMS['hybrid']
for lab, arch_ab, ut, um in ablation_configs:
    for seed in ABL_SEEDS:
        key = f'abl__{slug(lab)}__s{seed}'
        if done(key): continue
        if lab == 'Full Multi-Modal (Proposed)' and done(f'hybrid__w2v__s{seed}'):   # identical config -> reuse
            proba = load(f'hybrid__w2v__s{seed}'); tt = np.nan
        else:
            m_ab, tt, _ = train_dl(arch_ab, hp, seed=seed, epochs=EPOCHS, use_text=ut, use_meta=um)
            proba = m_ab.predict(feed(Xte, Mte, ut, um), batch_size=BATCH, verbose=0)
        record(key, {'Model': lab, 'Seed': seed, 'Type': 'Ablation', 'Embedding': 'Word2Vec init', **evaluate(yte, proba),
                     'Train time (s)': tt, 'Epochs': np.nan, 'Params': np.nan}, proba)
        log('ablation', lab, seed, round(runs[-1]['Macro-F1'], 4))
ab = pd.DataFrame([r for r in runs if r['Type'] == 'Ablation'])
abg = ab.groupby('Model')[METRICS].agg(['mean', 'std'])
ab_tab = pd.DataFrame({f'{m} {s}': abg[(m, s)] for m in METRICS for s in ['mean', 'std']}).fillna(0)
ab_tab = ab_tab.reindex([c[0] for c in ablation_configs])
ab_tab['Delta Macro-F1 vs Text-Only'] = ab_tab['Macro-F1 mean'] - ab_tab.loc['Text-Only (Parallel Hybrid)', 'Macro-F1 mean']
save_table(ab_tab, 'tbl_ablation_study')
abl_avg = {lab: np.mean([load(f'abl__{slug(lab)}__s{s}') for s in ABL_SEEDS], 0) for lab, *_ in ablation_configs}
save_table(pd.DataFrame([{'Comparison': 'Full Multi-Modal vs Text-Only (metadata gain)',
                          **paired_bootstrap(yte, abl_avg['Full Multi-Modal (Proposed)'], abl_avg['Text-Only (Parallel Hybrid)'])}]),
           'tbl_ablation_bootstrap', index=False)
fig, ax = plt.subplots(figsize=(12, 6.5))
order = ab_tab.sort_values('Macro-F1 mean').index
ax.barh(order, ab_tab.loc[order, 'Macro-F1 mean'], xerr=ab_tab.loc[order, 'Macro-F1 std'], capsize=5,
        color=[PALETTE['yellow'] if o.startswith('Full') else PALETTE['navy'] for o in order], edgecolor='black', linewidth=0.5)
for i, o in enumerate(order): ax.text(ab_tab.loc[o, 'Macro-F1 mean'] + 0.01, i, f"{ab_tab.loc[o, 'Macro-F1 mean']:.3f}", va='center', fontsize=13)
ax.set_xlim(max(0.0, np.floor(ab_tab['Macro-F1 mean'].min() * 10) / 10 - 0.1), 1.0); ax.set_xlabel('Macro-F1 (mean ± SD)'); ax.set_title('Feature-block & branch ablation')
savefig('fig_ablation_study')

# %% [markdown]
# ## 7 · Interpretability (RQ3): permutation importance, SHAP on metadata, token occlusion

# %%
import shap
HYB_MODEL = tf.keras.models.load_model(f'{MODELS}/hybrid_w2v_s{SEEDS[0]}_{TAG}.keras')
P0 = load(f'hybrid__w2v__s{SEEDS[0]}'); base_f1 = f1_score(yte, P0.argmax(1), average='macro')
perm_rows, rp = [], np.random.default_rng(SEED)
for j, col in enumerate(META_COLS):
    drops = []
    for _ in range(5):
        Ms = Mte.copy(); Ms[:, j] = rp.permutation(Ms[:, j])
        drops.append(base_f1 - f1_score(yte, HYB_MODEL.predict(feed(Xte, Ms), batch_size=BATCH, verbose=0).argmax(1), average='macro'))
    perm_rows.append({'Feature': col, 'Macro-F1 Drop (mean)': np.mean(drops), 'SD': np.std(drops)})
# text block permutation (shuffle whole token sequences across tweets) for scale comparison
drops = []
for _ in range(3):
    Xs = Xte[rp.permutation(len(Xte))]
    drops.append(base_f1 - f1_score(yte, HYB_MODEL.predict(feed(Xs, Mte), batch_size=BATCH, verbose=0).argmax(1), average='macro'))
perm_rows.append({'Feature': 'TEXT (all tokens, block)', 'Macro-F1 Drop (mean)': np.mean(drops), 'SD': np.std(drops)})
perm_df = pd.DataFrame(perm_rows).sort_values('Macro-F1 Drop (mean)'); save_table(perm_df, 'tbl_permutation_importance', index=False)
pm = perm_df[perm_df.Feature.isin(META_COLS)]
plt.figure(figsize=(10, 5)); plt.barh(pm.Feature, pm['Macro-F1 Drop (mean)'], xerr=pm.SD, color=PALETTE['navy'], capsize=5)
plt.axvline(0, color='black', lw=1); plt.xlabel('Macro-F1 drop when shuffled'); plt.title('Permutation importance — user metadata')
savefig('fig_permutation_importance')

bg_idx  = np.random.default_rng(SEED).choice(len(Xtr), BG_N, replace=False)
exp_idx = np.random.default_rng(SEED + 1).choice(len(Xte), EXP_N, replace=False)
shap_vals = np.zeros((EXP_N, len(META_COLS), 3))
for i, ii in enumerate(exp_idx):
    def f_meta(m_arr, ii=ii):
        return HYB_MODEL.predict([np.repeat(Xte[ii:ii+1], len(m_arr), 0), m_arr.astype('float32')], batch_size=1024, verbose=0)
    sv = shap.KernelExplainer(f_meta, Mtr[bg_idx]).shap_values(Mte[ii:ii+1], nsamples=64, silent=True)
    if isinstance(sv, list):
        for c in range(3): shap_vals[i, :, c] = sv[c][0]
    else: shap_vals[i] = np.asarray(sv)[0]
shap_imp = pd.DataFrame({'Feature': META_COLS, **{f'Mean |SHAP| ({c[:3]})': np.abs(shap_vals[:, :, k]).mean(0) for k, c in enumerate(CLASSES)},
                         'Mean |SHAP| (All)': np.abs(shap_vals).mean((0, 2))}).sort_values('Mean |SHAP| (All)', ascending=False)
save_table(shap_imp, 'tbl_shap_metadata', index=False)
shap.summary_plot(shap_vals[:, :, 2], features=Mte[exp_idx], feature_names=META_COLS, show=False, plot_size=(11, 5))
plt.title('SHAP — user metadata (Positive class)'); savefig('fig_shap_metadata_beeswarm')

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
occ_top = (occ[occ.Occurrences >= min_occ].sort_values('Mean prob. drop when removed', ascending=False)
           .groupby('Predicted class').head(10))
save_table(occ_top, 'tbl_token_occlusion_top', index=False)
fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
for a, c, col in zip(ax, CLASSES, [PALETTE['red'], PALETTE['grey'], PALETTE['teal']]):
    t = occ_top[occ_top['Predicted class'] == c].sort_values('Mean prob. drop when removed')
    a.barh(t.Token, t['Mean prob. drop when removed'], color=col); a.set_title(f'{c}: most influential words'); a.set_xlabel('prob. drop when removed')
savefig('fig_token_occlusion')

# %%
# ---------- Export artefacts for the planned Streamlit app + run summary ----------
pickle.dump(vocab, open(f'{MODELS}/vocab_{TAG}.pkl', 'wb')); pickle.dump(scaler, open(f'{MODELS}/scaler_{TAG}.pkl', 'wb'))
json.dump({'MAXLEN': MAXLEN, 'META_COLS': META_COLS, 'LOG_COLS': LOG_COLS, 'CLASSES': CLASSES, 'SEEDS': SEEDS,
           'BEST_PARAMS': BEST_PARAMS, 'EPOCHS': EPOCHS, 'BATCH': BATCH, 'MODE': MODE}, open(f'{MODELS}/config_{TAG}.json', 'w'))
save_table(pd.DataFrame({'item': ['MODE', 'GPU', 'Total runtime (min)', 'Seeds', 'Epochs (max, early stopping patience 2)', 'Batch size'],
                         'value': [MODE, str(tf.config.list_physical_devices('GPU')), round((time.time()-T_START)/60, 1), str(SEEDS), EPOCHS, BATCH]}),
           'tbl_run_info', index=False)
log('DONE. Outputs in', OUT)
