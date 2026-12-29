import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import ast, json, pickle, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import tensorflow as tf, keras, gensim, sklearn, nltk
from importlib.metadata import version
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

base = Path(__file__).resolve().parent
md = base / "models"
cfg = json.loads((md / "config_full.json").read_text())
with open(md / "vocab_full.pkl", "rb") as f:
    vocab = pickle.load(f)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    with open(md / "scaler_full.pkl", "rb") as f:
        scaler = pickle.load(f)
    scaler_warnings = [str(x.message) for x in w]

ns = dict(re=re, STOP=set(stopwords.words("english")) - {"no", "not", "nor", "against"},
          wnl=WordNetLemmatizer(), np=np, vocab=vocab, MAXLEN=cfg["MAXLEN"])
tree = ast.parse((base / "fyp_full_pipeline.py").read_text())
funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("clean_one", "encode")]
exec(compile(ast.Module(body=funcs, type_ignores=[]), "fyp_full_pipeline.py", "exec"), ns)
clean_one, encode = ns["clean_one"], ns["encode"]

model = tf.keras.models.load_model(md / "hybrid_w2v_s42_full.keras")
w2v = Word2Vec.load(str(md / "word2vec_full.model"))

default_raw = [float(np.expm1(scaler.mean_[i])) if c in cfg["LOG_COLS"] else float(scaler.mean_[i])
               for i, c in enumerate(cfg["META_COLS"])]

def run(text, meta, mean_metadata=False):
    clean = clean_one(text)
    x = encode([clean.split()])
    m = pd.DataFrame([meta], columns=cfg["META_COLS"]).astype(float)
    for c in cfg["LOG_COLS"]:
        m[c] = np.log1p(m[c])
    ms = scaler.transform(m).astype("float32")
    if mean_metadata:
        ms = np.zeros((1, 5), dtype="float32")
    variants = np.repeat(x, 1, axis=0)
    positions = np.where(x[0] > 1)[0]
    variants = np.repeat(x, len(positions) + 1, axis=0)
    for r, p in enumerate(positions, start=1):
        variants[r, p] = 0
    pr = model.predict([variants, np.repeat(ms, len(variants), axis=0)], batch_size=1024, verbose=0)
    c = int(pr[0].argmax())
    inv = {i: w for w, i in vocab.items()}
    return {
        "text": text, "clean": clean, "tokens": x[0].tolist(),
        "metadata_raw": None if mean_metadata else meta,
        "metadata_scaled": ms[0].tolist(),
        "probabilities": {k: float(v) for k, v in zip(cfg["CLASSES"], pr[0])},
        "prediction": cfg["CLASSES"][c],
        "occlusion": [{"token": inv[int(x[0, p])], "drop": float(pr[0, c] - pr[r, c])}
                      for r, p in enumerate(positions, start=1)],
    }

tweet = "@user This is an exciting chance to buy #Bitcoin! Prices look nice and the growth is worth watching https://example.com"
meta = dict(user_followers=1200, user_friends=350, user_favourites=2500, user_verified=0, n_hashtags=1)
main = run(tweet, meta)
negative = run("Bitcoin crash is terrible, this market is bad and I am worried about losing money", meta, True)
neutral = run("Bitcoin blockchain transaction was recorded on Tuesday morning according to the report", meta, True)

# Cross-check direct keyword-dictionary inputs against the positional list.
x = np.array(main["tokens"], dtype="int32")[None]
ms = np.array(main["metadata_scaled"], dtype="float32")[None]
direct = np.asarray(model({"input_layer": x, "input_layer_1": ms}, training=False))[0]
main_probs = np.array(list(main["probabilities"].values()))
assert np.isfinite(pr_all := np.concatenate([list(r["probabilities"].values()) for r in [main, negative, neutral]])).all()
for r in [main, negative, neutral]:
    assert np.isclose(sum(r["probabilities"].values()), 1, atol=1e-5)
assert np.allclose(direct, main_probs, atol=1e-5)

emb = model.get_layer("emb").get_weights()[0]
shared = [w for w in list(vocab)[:1000] if w in w2v.wv]
a = np.stack([emb[vocab[w]] for w in shared])
b = np.stack([w2v.wv[w] for w in shared])
cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)

out = {
 "versions": {"python": sys.version.split()[0], "tensorflow-cpu": version("tensorflow-cpu"),
              "tensorflow": tf.__version__, "keras": keras.__version__, "gensim": gensim.__version__,
              "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
              "nltk": nltk.__version__, "h5py": version("h5py")},
 "devices": [d.device_type for d in tf.config.list_physical_devices()],
 "inputs": [{"name": i.name, "shape": str(i.shape), "dtype": i.dtype} for i in model.inputs],
 "outputs": [{"name": o.name, "shape": str(o.shape), "dtype": o.dtype} for o in model.outputs],
 "vocab": {"type": type(vocab).__name__, "size": len(vocab), "min": min(vocab.values()), "max": max(vocab.values()),
           "first": list(vocab.items())[:10]},
 "scaler": {"features": scaler.feature_names_in_.tolist(), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "n_samples_seen": int(scaler.n_samples_seen_),
            "sklearn_version": getattr(scaler, "_sklearn_version", None),
            "inverse_log_mean": default_raw},
 "scaler_warnings": scaler_warnings,
 "word2vec": {"vocabulary": len(w2v.wv), "vector_size": int(w2v.wv.vector_size),
              "similar_bitcoin": [[w, float(s)] for w, s in w2v.wv.most_similar("bitcoin", topn=5)],
              "keras_embedding_shape": list(emb.shape),
              "mean_cosine_first_shared_words": float(cos.mean())},
 "samples": [main, negative, neutral],
 "direct_call_max_difference": float(np.max(np.abs(direct - main_probs))),
}
(base / "smoke_test_result.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
