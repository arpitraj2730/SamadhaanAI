"""Grievance Root-Cause Intelligence & Repeat-Complaint Prevention (CM Helpline 181)
Single-file Streamlit app: synthetic data -> NLP pipeline -> analytics -> dashboard.
Run: streamlit run app.py   (first run builds data automatically)
Recommend-only. Synthetic, redacted data. Aggregate locations. All outputs audit-logged."""
import os, re, json, sqlite3, random, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, f1_score, classification_report, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
try:
    os.makedirs(DATA_DIR, exist_ok=True)
    open(os.path.join(DATA_DIR, ".w"), "w").close()
except OSError:
    DATA_DIR = "/tmp/cmh_data"
    os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "cmh.db")
TRUTH_PATH = os.path.join(DATA_DIR, "truth.json")


# ======================================================================
# TAXONOMY
# ======================================================================
CAT2DEPT = {
    "Water Supply": "Public Health Engineering Dept",
    "Electricity": "Energy Dept (Discom)",
    "Food & Ration (PDS)": "Food, Civil Supplies & Consumer Protection",
    "Pension": "Social Justice & Disability Welfare",
    "Roads": "Public Works Dept",
    "Sanitation": "Urban Development & Housing Dept",
}

CAUSES = {
    "WAT_HP": dict(cat="Water Supply", cause="Handpump/borewell breakdown, no repair cycle",
        kw=["handpump", "hand pump", "borewell", "हैंडपंप", "बोरवेल"],
        action="Run a block-wide handpump audit and repair drive; assign a mechanic with a 72-hour repair SLA; schedule quarterly preventive maintenance.",
        en=["The handpump in our village has been broken for weeks, no drinking water",
            "Borewell near our locality is not working, we fetch water from far away"],
        hi=["हमारे गाँव का हैंडपंप कई हफ्तों से खराब है, पीने का पानी नहीं मिल रहा",
            "मोहल्ले का बोरवेल बंद पड़ा है, दूर से पानी लाना पड़ रहा है"],
        hl=["hamare gaon me handpump kharab hai, pani nahi aa raha"]),
    "WAT_PIPE": dict(cat="Water Supply", cause="Pipeline leakage / irregular tap supply",
        kw=["pipeline", "leak", "tap", "पाइपलाइन", "नल"],
        action="Survey and fix leakage points; publish a fixed supply timetable at the gram panchayat; add a pressure check at the tail end.",
        en=["Water pipeline is leaking on our street and the tap supply is irregular",
            "No water comes from the tap for days, pipeline is damaged"],
        hi=["हमारी गली में पाइपलाइन लीक हो रही है, नल में पानी अनियमित आता है",
            "नल में कई दिनों से पानी नहीं आ रहा, पाइपलाइन टूटी है"],
        hl=["gali me pipeline leak ho rahi hai, tap me pani nahi aata"]),
    "ELE_TRF": dict(cat="Electricity", cause="Overloaded / failed transformer, slow replacement",
        kw=["transformer", "voltage", "ट्रांसफार्मर", "वोल्टेज"],
        action="Replace or upgrade the overloaded transformer, add load monitoring, and keep a spare transformer at the sub-division.",
        en=["Transformer burnt in our area, low voltage for many days",
            "Electricity transformer is faulty and voltage keeps fluctuating, appliances damaged"],
        hi=["हमारे क्षेत्र का ट्रांसफार्मर जल गया है, कई दिनों से वोल्टेज कम है",
            "ट्रांसफार्मर खराब है और वोल्टेज घटता-बढ़ता रहता है, उपकरण खराब हो रहे हैं"],
        hl=["gaon ka transformer jal gaya, voltage bahut kam hai"]),
    "ELE_BILL": dict(cat="Electricity", cause="Faulty meter reading / wrong billing",
        kw=["bill", "meter", "बिल", "मीटर"],
        action="Audit meter readings in the area, hold a billing correction camp, and open a billing grievance counter.",
        en=["Received a wrong electricity bill, meter reading is incorrect",
            "Bill amount is very high though the meter shows low usage"],
        hi=["बिजली का बिल गलत आया है, मीटर रीडिंग सही नहीं है",
            "मीटर में कम खपत है फिर भी बिल बहुत ज्यादा भेजा गया"],
        hl=["bijli ka bill galat aaya hai, meter reading galat hai"]),
    "PDS_STOCK": dict(cat="Food & Ration (PDS)", cause="Fair-price shop stock leakage / irregular opening",
        kw=["ration shop", "fair price", "dealer", "grain", "डीलर", "दुकान", "अनाज"],
        action="Inspect the fair-price shop; reconcile stock against POS sales; enforce opening hours; run a social audit.",
        en=["Ration shop dealer is giving less grain than quota and keeps shop closed",
            "Fair price shop did not receive grain stock this month, dealer refuses supply"],
        hi=["राशन दुकान का डीलर कोटे से कम अनाज दे रहा है और दुकान बंद रखता है",
            "इस महीने दुकान में अनाज नहीं आया, डीलर राशन देने से मना कर रहा है"],
        hl=["ration shop ka dealer kam grain de raha hai, dukaan band rehti hai"]),
    "PDS_CARD": dict(cat="Food & Ration (PDS)", cause="Ration card applications / corrections stuck",
        kw=["ration card", "card", "राशन कार्ड", "कार्ड"],
        action="Hold a special ration-card camp, clear pending applications within 15 days, and bulk-process member corrections.",
        en=["Ration card application pending for months, new card not issued",
            "Names of family members missing from ration card, correction not done"],
        hi=["राशन कार्ड का आवेदन महीनों से लंबित है, नया कार्ड जारी नहीं हुआ",
            "राशन कार्ड में परिवार के सदस्यों के नाम छूट गए हैं, सुधार नहीं हुआ"],
        hl=["ration card ka application pending hai, card nahi bana"]),
    "PEN_DELAY": dict(cat="Pension", cause="Payment batch failures / delayed credit",
        kw=["credited", "delayed", "installment", "किस्त", "देरी", "जमा नहीं"],
        action="Reconcile the beneficiary payment file with the bank, release pending instalments in one batch, and add a payment-failure alert.",
        en=["Old age pension has not been credited for many months",
            "Widow pension installment is delayed, money not received in bank account"],
        hi=["वृद्धावस्था पेंशन कई महीनों से जमा नहीं हुई है",
            "विधवा पेंशन की किस्त में देरी है, बैंक खाते में पैसा नहीं आया"],
        hl=["pension kai mahine se credited nahi hui"]),
    "PEN_KYC": dict(cat="Pension", cause="Pension suspended over KYC / life-certificate gaps",
        kw=["kyc", "certificate", "केवाईसी", "प्रमाण पत्र"],
        action="Organise KYC / life-certificate camps at the panchayat, allow doorstep verification for the elderly, and send reminders before suspension.",
        en=["Pension stopped after KYC mismatch, officials ask for life certificate again and again",
            "Pension suspended because Aadhaar KYC not updated, no one guides us"],
        hi=["केवाईसी की गड़बड़ी बताकर पेंशन बंद कर दी गई, जीवन प्रमाण पत्र बार-बार मांगा जा रहा है",
            "आधार केवाईसी अपडेट न होने से पेंशन रोक दी गई, कोई मार्गदर्शन नहीं"],
        hl=["kyc ke naam par pension band kar di, life certificate maang rahe hain"]),
    "ROD_POT": dict(cat="Roads", cause="Potholes / no post-monsoon maintenance",
        kw=["pothole", "gadde", "गड्ढे"],
        action="Schedule patching on the affected stretch before the next monsoon and track defects in a maintenance log.",
        en=["Big potholes on the main road near our village, accidents are happening",
            "Road is full of potholes after rains and vehicles get damaged"],
        hi=["गाँव की मुख्य सड़क पर बड़े गड्ढे हैं, दुर्घटनाएं हो रही हैं",
            "बारिश के बाद सड़क पर गड्ढे ही गड्ढे हो गए हैं, वाहन खराब हो रहे हैं"],
        hl=["sadak par bade bade gadde aur pothole hain, accident ho rahe hain"]),
    "ROD_BRIDGE": dict(cat="Roads", cause="Culvert / small bridge damage",
        kw=["culvert", "puliya", "पुलिया"],
        action="Do a technical inspection of the culvert, carry out emergency repair, and add it to the annual maintenance plan.",
        en=["Culvert on the village link road has collapsed, we are cut off in rains",
            "Culvert is broken and no repair started, children cannot reach school"],
        hi=["गाँव की संपर्क सड़क की पुलिया टूट गई है, बारिश में रास्ता बंद हो जाता है",
            "पुलिया क्षतिग्रस्त है और मरम्मत शुरू नहीं हुई, बच्चे स्कूल नहीं जा पा रहे"],
        hl=["gaon ki puliya (culvert) toot gayi hai, barish me rasta band"]),
    "SAN_GARB": dict(cat="Sanitation", cause="Garbage collection route / vehicle gaps",
        kw=["garbage", "waste", "kachra", "कचरा"],
        action="Review the collection route and vehicle schedule, add trips or a vehicle, and add a ward-level supervisor check.",
        en=["Garbage is not collected from our street for many days, bad smell",
            "Waste collection vehicle does not come, garbage piles up"],
        hi=["हमारी गली से कई दिनों से कचरा नहीं उठाया गया, बदबू फैल रही है",
            "कचरा गाड़ी नहीं आती, कचरे के ढेर लगे हैं"],
        hl=["gali me kachra nahi uthta, garbage collection band hai"]),
    "SAN_DRAIN": dict(cat="Sanitation", cause="Blocked drains / sewage overflow",
        kw=["drain", "sewage", "nali", "नाली", "सीवर"],
        action="De-silt drains before the monsoon, fix the known choke points, and set a monthly cleaning schedule.",
        en=["Drain is blocked and sewage overflows onto the street",
            "Open drain overflowing, dirty water entering homes"],
        hi=["नाली जाम है और सीवर का गंदा पानी सड़क पर बह रहा है",
            "खुली नाली ओवरफ्लो हो रही है, गंदा पानी घरों में घुस रहा है"],
        hl=["nali jam hai, sewage overflow ho raha hai"]),
}

CAUSES_BY_CAT = {}
for _cid, _c in CAUSES.items():
    CAUSES_BY_CAT.setdefault(_c["cat"], []).append(_cid)


# ======================================================================
# SYNTHETIC DATA
# ======================================================================
DIST = {
    "Bhopal": (23.26, 77.41, ["Huzur", "Berasia", "Phanda"]),
    "Indore": (22.72, 75.86, ["Mhow", "Depalpur", "Sanwer"]),
    "Sagar": (23.84, 78.74, ["Bina", "Rehli", "Khurai"]),
    "Rewa": (24.53, 81.30, ["Huzur", "Mauganj", "Teonthar"]),
    "Gwalior": (26.22, 78.18, ["Dabra", "Bhitarwar", "Morar"]),
    "Satna": (24.58, 80.83, ["Nagod", "Raghurajnagar", "Amarpatan"]),
}
OFF = [(0.12, 0.10), (-0.10, 0.14), (0.04, -0.16)]
HN = ["रमेश", "सुनीता", "अनिल", "कमला", "राजू", "गीता"]
EN = ["Ramesh", "Sunita", "Anil", "Kamla", "Raju", "Geeta"]
FILL = {"en": ["", "", "Please help.", "Urgent!", "Kindly look into it."],
        "hi": ["", "", "कृपया मदद करें।", "जल्द कार्रवाई करें।"],
        "hl": ["", "", "please madad karein", "jaldi karo"]}
SINCE = {"en": "Since {n} days.", "hi": "{n} दिन से परेशानी है।", "hl": "{n} din se pareshani hai."}
CLONE = {"en": " Please resolve.", "hi": " कृपया समाधान करें।", "hl": " please solve karo."}


def _text(cid, lang, rng):
    t = rng.choice(CAUSES[cid][lang])
    parts = [t + ".", SINCE[lang].format(n=rng.randint(2, 60)), rng.choice(FILL[lang])]
    s = " ".join(p for p in parts if p)
    if rng.random() < 0.35:  # fake PII
        ph = str(rng.choice([9, 8, 7])) + "".join(str(rng.randint(0, 9)) for _ in range(9))
        if lang == "en":
            s = f"My name is {rng.choice(EN)}. " + s + f" Mobile {ph}"
        elif lang == "hi":
            s = f"मेरा नाम {rng.choice(HN)} है। " + s + f" मोबाइल {ph}"
        else:
            s = f"mera naam {rng.choice(EN)} hai. " + s + f" mobile {ph}"
    return s


def generate(n_base=620, seed=7):
    rng = random.Random(seed)
    now = dt.datetime.now().replace(minute=0, second=0, microsecond=0)
    rows = []

    def add(dist, blk, cid, days_ago, rp):
        lang = rng.choices(["en", "hi", "hl"], [.4, .4, .2])[0]
        t = now - dt.timedelta(days=days_ago, hours=rng.randint(0, 9))
        status = rng.choices(["Resolved", "Closed", "In Progress", "Open"],
                             [.45, .40, .10, .05] if days_ago > 30 else [.15, .15, .30, .40])[0]
        lat, lon, blocks = DIST[dist]
        o = OFF[blocks.index(blk)]
        rows.append(dict(text_raw=_text(cid, lang, rng), language=lang, true_category=CAUSES[cid]["cat"],
                         true_cause=cid, district=dist, block=blk, lat=round(lat + o[0], 3),
                         lon=round(lon + o[1], 3), created_at=t.isoformat(timespec="seconds"),
                         status=status, reopened=int(rng.random() < rp), true_dup=0))

    ids = list(CAUSES)
    for _ in range(n_base):
        d = rng.choice(list(DIST)); add(d, rng.choice(DIST[d][2]), rng.choice(ids), rng.randint(0, 119), .08)
    for _ in range(55): add("Sagar", "Bina", "WAT_HP", rng.randint(0, 20), .30)
    for _ in range(45): add("Rewa", "Mauganj", "PDS_STOCK", rng.randint(0, 59), .35)
    for _ in range(50): add("Indore", "Mhow", "ELE_TRF", rng.randint(41, 75), .40)
    for _ in range(4): add("Indore", "Mhow", "ELE_TRF", rng.randint(0, 39), .10)
    for _ in range(40): add("Bhopal", "Berasia", "SAN_DRAIN", rng.randint(0, 119), .30)
    # genuine near-duplicate re-submissions
    for r in rng.sample(rows, int(len(rows) * .07)):
        c = dict(r)
        c["text_raw"] = r["text_raw"] + CLONE[r["language"]]
        c["created_at"] = (dt.datetime.fromisoformat(r["created_at"]) + dt.timedelta(hours=rng.randint(1, 48))).isoformat(timespec="seconds")
        c["true_dup"] = 1; c["reopened"] = 0
        rows.append(c)
    df = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    df.insert(0, "id", [f"CMH-{i + 1:05d}" for i in range(len(df))])
    df["department"] = df.true_category.map(lambda c: c)  # replaced by pipeline
    truth = {"emerging": {"district": "Sagar", "block": "Bina", "cause": "WAT_HP",
                          "onset": (now - dt.timedelta(days=20)).isoformat()},
             "intervention": {"key": "Indore|Mhow|ELE_TRF", "days_ago": 40}}
    return df.drop(columns=["department"]), truth


# ======================================================================
# DATABASE + AUDIT LOG
# ======================================================================
SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, component TEXT, ref TEXT, output TEXT);
CREATE TABLE IF NOT EXISTS decisions(key TEXT PRIMARY KEY, status TEXT, reason TEXT, decided_at TEXT);
CREATE TABLE IF NOT EXISTS interventions(key TEXT PRIMARY KEY, action TEXT, start_date TEXT, status TEXT, completed_at TEXT);
"""


def conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.executescript(SCHEMA)
    return c


def ts():
    return dt.datetime.now().isoformat(timespec="seconds")


def _j(o):
    return json.dumps(o, ensure_ascii=False, default=str)


def audit(c, component, ref, output):
    c.execute("INSERT INTO audit_log(ts,component,ref,output) VALUES(?,?,?,?)", (ts(), component, str(ref), _j(output)))
    c.commit()


def audit_bulk(c, component, items):
    t = ts()
    c.executemany("INSERT INTO audit_log(ts,component,ref,output) VALUES(?,?,?,?)",
                  [(t, component, str(r), _j(o)) for r, o in items])
    c.commit()


def audit_once(c, component, ref, output):
    if not c.execute("SELECT 1 FROM audit_log WHERE component=? AND ref=?", (component, str(ref))).fetchone():
        audit(c, component, ref, output)


def table(c, name):
    return pd.read_sql(f"SELECT * FROM {name}", c)


def decide(c, key, status, reason=""):
    c.execute("INSERT OR REPLACE INTO decisions VALUES(?,?,?,?)", (key, status, reason, ts()))
    c.commit()
    audit(c, "officer_feedback", key, {"decision": status, "reason": reason})


def start_intervention(c, key, action, start):
    c.execute("INSERT OR IGNORE INTO interventions VALUES(?,?,?,?,NULL)", (key, action, str(start), "In Progress"))
    c.commit()


def complete(c, key, when):
    c.execute("UPDATE interventions SET status='Completed', completed_at=? WHERE key=?", (str(when), key))
    c.commit()
    audit(c, "intervention_closed", key, {"completed_at": str(when)})


# ======================================================================
# NLP PIPELINE
# ======================================================================
PII = [
    (re.compile(r"(?<!\d)(?:\+?91[\-\s]?)?[6-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"), "[ID]"),
    (re.compile(r"(मेरा नाम\s+)\S+"), r"\1[NAME]"),
    (re.compile(r"(?i)(my name is\s+)[A-Za-z]+"), r"\1[NAME]"),
    (re.compile(r"(?i)(mera naam\s+)\S+"), r"\1[NAME]"),
    (re.compile(r"(?i)(shri|smt|श्रीमती|श्री)\.?\s+\S+"), "[NAME]"),
]


def redact(t):
    for rx, rep in PII:
        t = rx.sub(rep, t)
    return t


def normalize(t):
    t = re.sub(r"\[(NAME|PHONE|ID)\]", " ", t)
    t = re.sub(r"[.,!?;:()\"'।\-]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()


class Embedder:
    ST_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self):
        self.backend, self.model, self.vec, self.svd = "tfidf", None, None, None

    def _st(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.ST_NAME)

    def fit_transform(self, texts):
        if os.environ.get("NO_ST") != "1":
            try:
                self._st(); self.backend = "sentence-transformers"
                return self.transform(texts)
            except Exception as e:
                print("sentence-transformers unavailable, using TF-IDF fallback:", repr(e)[:120])
        self.backend = "tfidf"
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(min(120, X.shape[1] - 1), random_state=0)
        return self._n(self.svd.fit_transform(X))

    def transform(self, texts):
        if self.backend == "sentence-transformers":
            self._st()
            return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return self._n(self.svd.transform(self.vec.transform(texts)))

    @staticmethod
    def _n(Z):
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)

    def __getstate__(self):
        d = self.__dict__.copy(); d["model"] = None
        return d


def keyword_cause(cat, text):
    votes = {cid: sum(k.lower() in text for k in CAUSES[cid]["kw"]) for cid in CAUSES_BY_CAT[cat]}
    cid = max(votes, key=votes.get)
    return cid if votes[cid] > 0 else "UNKNOWN"


def find_duplicates(df, E, thr=0.90, days=3):
    """Near-duplicate = same block, within `days`, cosine >= thr. Union-find groups."""
    n = len(df)
    S = E @ E.T
    loc = pd.factorize(df.district + "|" + df.block)[0]
    t = pd.to_datetime(df.created_at)
    d = ((t - t.min()).dt.total_seconds() / 86400).values
    m = np.triu((S >= thr) & (loc[:, None] == loc[None, :]) & (np.abs(d[:, None] - d[None, :]) <= days), 1)
    parent = list(range(n))

    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i, j in zip(*np.nonzero(m)):
        parent[f(j)] = f(i)
    groups = {}
    for i in range(n):
        groups.setdefault(f(i), []).append(i)
    df["dup_group"], df["is_dup"] = "", 0
    for idx in groups.values():
        if len(idx) > 1:
            df.loc[idx, "dup_group"] = f"DG-{idx[0] + 1:05d}"
            df.loc[idx[1:], "is_dup"] = 1
    return df


def cluster_causes(df, E):
    """Cluster inside each predicted category (k by silhouette), then label each cluster
    with the root cause whose bilingual keywords it matches most (explainable)."""
    df["cluster"], df["cause"], df["cause_conf"] = "", "UNKNOWN", 0.0
    for cat, g in df.groupby("pred_category"):
        idx = g.index.to_numpy(); X = E[idx]
        labels, best = np.zeros(len(idx), int), -1
        for k in range(4, min(9, len(idx))):
            lab = KMeans(k, n_init=5, random_state=0).fit_predict(X)
            sc = silhouette_score(X, lab)
            if sc > best:
                best, labels = sc, lab
        for l in np.unique(labels):
            m = idx[labels == l]
            texts = [normalize(df.text_redacted[i]) for i in m]
            votes = {cid: sum(any(k.lower() in t for k in CAUSES[cid]["kw"]) for t in texts)
                     for cid in CAUSES_BY_CAT[cat]}
            cid = max(votes, key=votes.get)
            conf = votes[cid] / len(m)
            if votes[cid] == 0:
                cid = "UNKNOWN"
            df.loc[m, "cluster"] = f"{cat[:3].upper()}-{l}"
            df.loc[m, "cause"] = cid
            df.loc[m, "cause_conf"] = round(conf, 2)
    return df


def run_pipeline(raw):
    df = raw.copy().sort_values("created_at").reset_index(drop=True)
    df["text_redacted"] = df.text_raw.map(redact)
    emb = Embedder()
    E = emb.fit_transform(df.text_redacted.map(normalize).tolist())
    clf = LogisticRegression(max_iter=3000, C=10)
    proba = cross_val_predict(clf, E, df.true_category, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")  # out-of-fold = honest predictions
    clf.fit(E, df.true_category)
    df["pred_category"] = clf.classes_[proba.argmax(1)]
    df["pred_conf"] = proba.max(1).round(3)
    df["department"] = df.pred_category.map(CAT2DEPT)
    df = find_duplicates(df, E)
    df = cluster_causes(df, E)
    df["is_repeat"] = ((df.reopened == 1) | (df.is_dup == 1)).astype(int)
    df["embedder"] = emb.backend
    return df


def analyze(text, emb, clf, df, E, thr=0.90):
    """Live single-complaint analysis (used by dashboard + API)."""
    red = redact(text)
    norm = normalize(red)
    x = emb.transform([norm])[0]
    p = clf.predict_proba([x])[0]
    cat = str(clf.classes_[p.argmax()])
    sims = E @ x
    top = np.argsort(-sims)[:3]
    cid = keyword_cause(cat, norm)
    return dict(redacted=red, category=cat, department=CAT2DEPT[cat], confidence=round(float(p.max()), 3),
                cause=cid, cause_label=CAUSES.get(cid, {}).get("cause", "Unclassified"),
                action=CAUSES.get(cid, {}).get("action", "Route to officer for manual review."),
                near_duplicate=bool(sims[top[0]] >= thr),
                similar=[(df.id.iloc[i], round(float(sims[i]), 3), df.text_redacted.iloc[i]) for i in top])


def load_models(df):
    """Rebuild embedder + classifier from stored (redacted) text for the live analyzer."""
    emb = Embedder()
    E = emb.fit_transform(df.text_redacted.map(normalize).tolist())
    clf = LogisticRegression(max_iter=3000, C=10).fit(E, df.true_category)
    return emb, clf, E


# ======================================================================
# ANALYTICS
# ======================================================================
D = pd.Timedelta
KEYS = ["district", "block", "cause"]


def prep(df):
    d = df.copy()
    d["t"] = pd.to_datetime(d.created_at)
    return d


def hotspots(df, win=30):
    """Repeat detection by location + service (block x root cause) with growth vs previous window."""
    d = prep(df); d = d[d.cause != "UNKNOWN"]; now = d.t.max()
    rec = d[d.t > now - D(days=win)]
    prev = d[(d.t <= now - D(days=win)) & (d.t > now - D(days=2 * win))]
    g = rec.groupby(KEYS).agg(n=("id", "count"), repeat_rate=("is_repeat", "mean"), dups=("is_dup", "sum"),
                              lat=("lat", "first"), lon=("lon", "first")).reset_index()
    p = prev.groupby(KEYS).size().rename("prev_n").reset_index()
    g = g.merge(p, on=KEYS, how="left").fillna({"prev_n": 0})
    g["growth"] = ((g.n + 1) / (g.prev_n + 1)).round(2)
    g["score"] = (g.n * (0.5 + g.repeat_rate) * np.sqrt(g.growth.clip(upper=9))).round(1)
    g["flag"] = (g.n >= 8) & ((g.repeat_rate >= 0.25) | (g.growth >= 2))
    g["key"] = g.district + "|" + g.block + "|" + g.cause
    return g.sort_values("score", ascending=False).reset_index(drop=True)


def alerts(df, recent=14, base=90):
    """Emerging-issue alert: last 14 days vs average 14-day volume of the prior 90 days."""
    d = prep(df); d = d[d.cause != "UNKNOWN"]; now = d.t.max()
    r = d[d.t > now - D(days=recent)]
    b = d[(d.t <= now - D(days=recent)) & (d.t > now - D(days=recent + base))]
    g = r.groupby(KEYS).agg(recent=("id", "count"), first_seen=("t", "min")).reset_index()
    bb = (b.groupby(KEYS).size() / (base / recent)).rename("base_per14").reset_index()
    g = g.merge(bb, on=KEYS, how="left").fillna({"base_per14": 0})
    g["ratio"] = ((g.recent + 1) / (g.base_per14 + 1)).round(1)
    g = g[(g.recent >= 8) & (g.ratio >= 3)].sort_values("ratio", ascending=False)
    g["first_seen"] = g.first_seen.dt.date.astype(str)
    return g.reset_index(drop=True)


def time_to_detect(df, truth):
    """Days from true onset until the rolling 7-day rule would have fired."""
    e = truth["emerging"]; d = prep(df)
    d = d[(d.district == e["district"]) & (d.block == e["block"]) & (d.cause == e["cause"])]
    onset = pd.Timestamp(e["onset"])
    for k in range(0, 21):
        day = onset + D(days=k)
        w = ((d.t > day - D(days=7)) & (d.t <= day)).sum()
        base = ((d.t <= day - D(days=7)) & (d.t > day - D(days=67))).sum() / (60 / 7)
        if w >= 6 and (w + 1) / (base + 1) >= 3:
            return k
    return None


def explain(row, df):
    d = prep(df); now = d.t.max()
    s = d[(d.district == row.district) & (d.block == row.block) & (d.cause == row.cause) & (d.t > now - D(days=30))]
    txt = s.text_redacted.str.lower()
    hits = sorted(((int(txt.str.contains(k.lower(), regex=False).sum()), k) for k in CAUSES[row.cause]["kw"]), reverse=True)
    top = ", ".join(f"'{k}' ({c})" for c, k in hits[:3] if c)
    langs = ", ".join(f"{k}: {v}" for k, v in s.language.value_counts().items())
    sample = s.sort_values("pred_conf", ascending=False).text_redacted.iloc[0] if len(s) else ""
    return (f"**{int(row.n)} complaints in the last 30 days** vs {int(row.prev_n)} in the prior 30 "
            f"({row.growth}x). **{row.repeat_rate:.0%}** were repeats (reopened or near-duplicate; {int(row.dups)} near-duplicates).\n\n"
            f"Grouped as *{CAUSES[row.cause]['cause']}* because complaints in this cluster share keywords: {top}. "
            f"Languages: {langs}.\n\nExample (redacted): _{sample}_")


def effect(df, key, start, win=30):
    dist, blk, cause = key.split("|")
    d = prep(df); now = d.t.max()
    d = d[(d.district == dist) & (d.block == blk) & (d.cause == cause)]
    start = pd.Timestamp(start)
    before = int(((d.t >= start - D(days=win)) & (d.t < start)).sum())
    days_after = max(1, min(win, (now - start).days))
    after = int(((d.t >= start) & (d.t <= start + D(days=days_after))).sum())
    rate_a = after / days_after * win
    return dict(before_30d=before, after_30d_equiv=round(rate_a, 1), days_since=(now - start).days,
                change_pct=round((rate_a - before) / before * 100, 1) if before else None)


def metrics(df, c, truth):
    o = {}
    o["f1_macro"] = f1_score(df.true_category, df.pred_category, average="macro")
    o["f1_weighted"] = f1_score(df.true_category, df.pred_category, average="weighted")
    o["report"] = pd.DataFrame(classification_report(df.true_category, df.pred_category, output_dict=True)).T.round(3)
    lab = sorted(df.true_category.unique())
    o["cm"] = pd.DataFrame(confusion_matrix(df.true_category, df.pred_category, labels=lab), index=lab, columns=lab)
    o["cause_acc"] = float((df.cause == df.true_cause).mean())
    tp = int(((df.is_dup == 1) & (df.true_dup == 1)).sum())
    o["dup_precision"] = tp / max(1, int(df.is_dup.sum())); o["dup_recall"] = tp / max(1, int(df.true_dup.sum()))
    d = prep(df); now = d.t.max()
    o["repeat_last30"] = float(d[d.t > now - D(days=30)].is_repeat.mean())
    o["repeat_prev30"] = float(d[(d.t <= now - D(days=30)) & (d.t > now - D(days=60))].is_repeat.mean())
    o["repeat_overall"] = float(d.is_repeat.mean())
    dec, iv = table(c, "decisions"), table(c, "interventions")
    o["n_decisions"] = len(dec)
    o["accept_rate"] = float((dec.status == "accepted").mean()) if len(dec) else None
    o["closure_rate"] = float((iv.status == "Completed").mean()) if len(iv) else None
    o["ttd_days"] = time_to_detect(df, truth)
    return o


# ======================================================================
# BUILD
# ======================================================================
def build_all(n_base=620):
    raw, truth = generate(n_base)
    df = run_pipeline(raw)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    c = conn()
    os.makedirs(os.path.dirname(TRUTH_PATH), exist_ok=True)
    json.dump(truth, open(TRUTH_PATH, "w"))
    # only redacted text is stored; raw text never enters the DB
    df.drop(columns=["text_raw"]).to_sql("complaints", c, index=False, if_exists="replace")
    audit_bulk(c, "nlp_pipeline", [
        (r.id, dict(category=r.pred_category, conf=r.pred_conf, cluster=r.cluster, cause=r.cause,
                    dup_group=r.dup_group, embedder=r.embedder)) for r in df.itertuples()])
    # seed history so intervention tracking and acceptance rate have something to show
    now = pd.to_datetime(df.created_at).max()
    key = truth["intervention"]["key"]
    start = (now - pd.Timedelta(days=truth["intervention"]["days_ago"])).date()
    decide(c, key, "accepted", "Seeded demo: transformer replaced")
    start_intervention(c, key, CAUSES["ELE_TRF"]["action"], start)
    complete(c, key, (now - pd.Timedelta(days=5)).date())
    decide(c, "Gwalior|Dabra|ROD_POT", "rejected", "Seeded demo: already scheduled under road programme")
    return df




# ======================================================================
# DASHBOARD
# ======================================================================
def main():
    st.set_page_config(page_title="Grievance Root-Cause Intelligence", page_icon="🧭", layout="wide")

    if not os.path.exists(DB_PATH):
        with st.spinner("First run: generating synthetic data and running the NLP pipeline (about a minute)..."):
            build_all()


    @st.cache_data
    def load():
        df = table(conn(), "complaints")
        df["cause_label"] = df.cause.map(lambda x: CAUSES.get(x, {}).get("cause", "Unclassified"))
        return df, json.load(open(TRUTH_PATH))


    @st.cache_resource
    def models():
        return load_models(df)


    df, truth = load()
    c = conn()
    d = prep(df)
    now = d.t.max()
    m = metrics(df, c, truth)
    dec = table(c, "decisions").set_index("key")
    lab = lambda cid: CAUSES.get(cid, {}).get("cause", "Unclassified")

    with st.sidebar:
        st.title("🧭 Root-Cause Intelligence")
        st.caption("CM Helpline 181 · MP Public Service Management Dept")
        st.markdown(f"**Data as of:** {now.date()}  \n**Embedder:** {df.embedder.iloc[0]}")
        st.info("Guardrails: synthetic data only · names/phones redacted · block/district level only · "
                "recommend-only (no action against complainants or officers) · every model output is audit-logged.")

    st.title("Grievance Root-Cause Intelligence & Repeat-Complaint Prevention")
    tabs = st.tabs(["📊 Overview", "🗺️ Map", "🚨 Alerts", "✅ Recommendations", "📈 Interventions",
                    "🧪 Evaluation", "🔍 Live analyzer", "🧾 Audit log"])

    hs_all = hotspots(df)
    flagged = hs_all[hs_all.flag]
    al = alerts(df)

    with tabs[0]:
        k = st.columns(5)
        k[0].metric("Complaints", f"{len(df):,}")
        k[1].metric("Repeat rate (30d)", f"{m['repeat_last30']:.0%}", f"{(m['repeat_last30'] - m['repeat_prev30']) * 100:+.1f} pts vs prev 30d", delta_color="inverse")
        k[2].metric("Hotspots flagged", len(flagged))
        k[3].metric("Emerging alerts", len(al))
        k[4].metric("Near-duplicates", int(df.is_dup.sum()))
        w = d.set_index("t").resample("W").agg(total=("id", "count"), repeats=("is_repeat", "sum")).reset_index()
        st.plotly_chart(px.line(w, x="t", y=["total", "repeats"], title="Weekly complaints vs repeat complaints"), use_container_width=True)
        a, b = st.columns(2)
        a.plotly_chart(px.bar(df.cause_label.value_counts().reset_index(), x="count", y="cause_label", orientation="h",
                              title="Root-cause clusters (volume)"), use_container_width=True)
        b.plotly_chart(px.bar(df.groupby("district").is_repeat.mean().reset_index(), x="district", y="is_repeat",
                              title="Repeat rate by district"), use_container_width=True)

    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        win = c1.radio("Window (days)", [30, 60, 90], horizontal=True)
        lvl = c2.radio("Level", ["Block", "District"], horizontal=True)
        sel = c3.multiselect("Root cause", sorted(df.cause.unique()), format_func=lab)
        h = hotspots(df, win)
        if sel: h = h[h.cause.isin(sel)]
        if lvl == "District":
            h = h.groupby("district").agg(n=("n", "sum"), repeat_rate=("repeat_rate", "mean"), lat=("lat", "mean"), lon=("lon", "mean")).reset_index()
            h["block"] = "(all)"
        h["cause_top"] = h.get("cause", "")
        fig = px.scatter_mapbox(h, lat="lat", lon="lon", size="n", color="repeat_rate", color_continuous_scale="YlOrRd",
                                hover_data=[x for x in ["district", "block", "cause", "n", "growth"] if x in h.columns],
                                zoom=5.4, center={"lat": 23.9, "lon": 78.6}, size_max=40, height=560)
        fig.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Bubble = complaint volume, colour = repeat rate. Aggregated at block/district centroids only.")

    with tabs[2]:
        st.subheader("Emerging issues (last 14 days vs prior 90-day baseline)")
        if al.empty:
            st.success("No emerging issues.")
        for _, r in al.iterrows():
            st.error(f"**{r.district} › {r.block}: {lab(r.cause)}** — {int(r.recent)} complaints in 14 days, "
                     f"{r.ratio}x the usual rate (first seen {r.first_seen}).")
        st.caption(f"Time to detect on the planted emerging issue: **{m['ttd_days']} days** after onset.")

    with tabs[3]:
        st.subheader("Preventive action recommendations (officer decides — nothing is automated)")
        for _, r in flagged.head(8).iterrows():
            info = CAUSES[r.cause]
            status = dec.status.get(r.key, "pending")
            audit_once(c, "recommendation", r.key, dict(n=int(r.n), repeat_rate=round(r.repeat_rate, 2), action=info["action"]))
            with st.container(border=True):
                st.markdown(f"#### {r.district} › {r.block} — {info['cause']}")
                q = st.columns(4)
                q[0].metric("Complaints (30d)", int(r.n)); q[1].metric("Growth", f"{r.growth}x")
                q[2].metric("Repeat rate", f"{r.repeat_rate:.0%}"); q[3].metric("Department", info["cat"])
                with st.expander("Why was this flagged?"):
                    st.markdown(explain(r, df))
                st.success(f"**Recommended action:** {info['action']}")
                if status == "pending":
                    reason = st.text_input("Reason (optional)", key=f"r_{r.key}")
                    b1, b2, _ = st.columns([1, 1, 5])
                    if b1.button("✅ Accept", key=f"a_{r.key}"):
                        decide(c, r.key, "accepted", reason)
                        start_intervention(c, r.key, info["action"], now.date())
                        st.rerun()
                    if b2.button("❌ Reject", key=f"x_{r.key}"):
                        decide(c, r.key, "rejected", reason); st.rerun()
                else:
                    st.info(f"Officer decision: **{status}**")

    with tabs[4]:
        iv = table(c, "interventions")
        if iv.empty:
            st.info("Accept a recommendation to start tracking it.")
        rows = []
        for _, r in iv.iterrows():
            e = effect(df, r.key, r.start_date)
            rows.append({"key": r.key, "status": r.status, "started": r.start_date, **e})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            key = st.selectbox("Inspect intervention", [x["key"] for x in rows])
            row = iv[iv.key == key].iloc[0]
            dist, blk, cause = key.split("|")
            s = d[(d.district == dist) & (d.block == blk) & (d.cause == cause)]
            wk = s.set_index("t").resample("W").size().reset_index(name="complaints")
            fig = px.line(wk, x="t", y="complaints", markers=True, title=f"Weekly complaints: {dist} › {blk} — {lab(cause)}")
            fig.add_shape(type="line", x0=row.start_date, x1=row.start_date, y0=0, y1=1, yref="paper", line=dict(dash="dash", color="red"))
            fig.add_annotation(x=row.start_date, y=1, yref="paper", text="Action started", showarrow=False)
            st.plotly_chart(fig, use_container_width=True)
            if row.status != "Completed" and st.button("Mark action completed"):
                complete(c, key, now.date()); st.rerun()

    with tabs[5]:
        k = st.columns(4)
        k[0].metric("Classification macro-F1", f"{m['f1_macro']:.3f}")
        k[1].metric("Root-cause accuracy", f"{m['cause_acc']:.1%}")
        k[2].metric("Dedup precision / recall", f"{m['dup_precision']:.2f} / {m['dup_recall']:.2f}")
        k[3].metric("Time to detect (days)", m["ttd_days"])
        k = st.columns(4)
        k[0].metric("Root-cause acceptance", "n/a" if m["accept_rate"] is None else f"{m['accept_rate']:.0%}", f"{m['n_decisions']} decisions")
        k[1].metric("Action closure rate", "n/a" if m["closure_rate"] is None else f"{m['closure_rate']:.0%}")
        k[2].metric("Repeat rate last 30d", f"{m['repeat_last30']:.1%}")
        k[3].metric("Repeat rate prev 30d", f"{m['repeat_prev30']:.1%}")
        st.caption("Classification predictions are 5-fold out-of-fold. Acceptance/closure update live as you click Accept/Reject.")
        a, b = st.columns(2)
        a.dataframe(m["report"], use_container_width=True)
        b.plotly_chart(px.imshow(m["cm"], text_auto=True, title="Confusion matrix (true × predicted)"), use_container_width=True)

    with tabs[6]:
        st.subheader("Analyze a new complaint (Hindi / English / Hinglish)")
        txt = st.text_area("Complaint", "मेरा नाम रमेश है। हमारे गाँव का हैंडपंप 3 हफ्ते से खराब है। मोबाइल 9876543210", height=100)
        if st.button("Analyze"):
            emb, clf, E = models()
            r = analyze(txt, emb, clf, df, E)
            audit(c, "live_analyze", "ui", {k: r[k] for k in ("category", "confidence", "cause", "near_duplicate")})
            st.markdown(f"**Redacted:** {r['redacted']}")
            x = st.columns(3)
            x[0].metric("Category", r["category"]); x[1].metric("Department", r["department"]); x[2].metric("Confidence", r["confidence"])
            st.markdown(f"**Likely root cause:** {r['cause_label']}  \n**Suggested prevention:** {r['action']}")
            st.warning("Near-duplicate of an existing complaint") if r["near_duplicate"] else st.caption("Not a near-duplicate.")
            st.markdown("**Most similar past complaints**")
            st.dataframe(pd.DataFrame(r["similar"], columns=["id", "similarity", "text (redacted)"]), use_container_width=True)

    with tabs[7]:
        log = pd.read_sql("SELECT * FROM audit_log ORDER BY id DESC LIMIT 300", c)
        st.dataframe(log, use_container_width=True)
        st.download_button("Download audit log (CSV)", pd.read_sql("SELECT * FROM audit_log", c).to_csv(index=False), "audit_log.csv")


main()
