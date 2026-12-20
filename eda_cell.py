# ===== EDA for RNAInteract data (run in a Colab cell AFTER the setup cells that create rnainteract/) =====
import os, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from rnainteract.config import Config
from rnainteract import data as D

OUT = "results/eda"; os.makedirs(OUT, exist_ok=True)
cfg = Config()

def load(kind):
    return D.load_bpseq_tar(D.BPSEQ_SOURCES[kind], kind, cache_dir="/tmp")   # same loader the experiments use

def describe(df):
    """one row per RNA: length, GC, fraction of nucleotides paired, number of base pairs, pseudoknot flag"""
    s, st = df["sequence"].str.upper().str.replace("T", "U"), df["secondary_structure"]
    n = s.str.len()
    gc = s.map(lambda x: (x.count("G") + x.count("C")) / max(len(x), 1))
    npairs = st.map(lambda x: x.count("(") + x.count("["))
    return df.assign(n_nt=n, gc=gc, n_pairs=npairs, paired_frac=2 * npairs / n,
                     pseudoknot=st.str.contains(r"\[", regex=True),
                     bad_alphabet=~s.str.fullmatch("[ACGU]+"))

def family_summary(d):
    g = d.groupby("family")
    return pd.DataFrame({"n": g.size(), "len_min": g.n_nt.min(), "len_median": g.n_nt.median(), "len_max": g.n_nt.max(),
                         "gc_mean": g.gc.mean().round(3), "paired_frac_mean": g.paired_frac.mean().round(3),
                         "pseudoknot_%": (100 * g.pseudoknot.mean()).round(1),
                         "unique_seq": g.sequence.nunique()}).sort_values("n", ascending=False)

summaries = {}
for kind in ("rnastralign", "archiveii"):
    raw = describe(load(kind))
    print(f"\n================ {kind.upper()} ================")
    print("records:", len(raw), "| unparseable files skipped:", raw.attrs.get("n_unparseable"))
    print("exact duplicate sequences:", int(raw.sequence.duplicated().sum()),
          "| records with non-ACGU letters:", int(raw.bad_alphabet.sum()),
          "| pseudoknotted:", int(raw.pseudoknot.sum()))
    fs = family_summary(raw); summaries[kind] = fs
    display(fs); fs.to_csv(f"{OUT}/{kind}_family_summary.csv")
    # cleaning funnel used by the experiments (length cap, alphabet, duplicates, pseudoknots, ...)
    D.clean_pool(raw[["id", "sequence", "secondary_structure", "family"]], cfg)
    print("\ncleaning funnel (what the experiments keep):"); display(D.clean_pool.report)
    D.clean_pool.report.to_csv(f"{OUT}/{kind}_cleaning_funnel.csv", index=False)

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    fs["n"].plot.bar(ax=ax[0], color="#4c78a8"); ax[0].set_title("records per family"); ax[0].set_yscale("log")
    for f, g in raw.groupby("family"): ax[1].hist(g.n_nt.clip(upper=800), bins=40, alpha=.5, label=f)
    ax[1].set_title("length (nt, clipped at 800)"); ax[1].legend(fontsize=6)
    raw.boxplot("gc", by="family", ax=ax[2], rot=45); ax[2].set_title("GC content"); ax[2].set_xlabel("")
    raw.boxplot("paired_frac", by="family", ax=ax[3], rot=45); ax[3].set_title("fraction of nt paired"); ax[3].set_xlabel("")
    plt.suptitle(f"{kind}: raw data"); plt.tight_layout(); plt.savefig(f"{OUT}/{kind}_raw_overview.png", dpi=150); plt.show()

# ---- the 120 RNAs the experiments actually used (main) and the transfer set ----
for name, path in (("main", "results/data/main_records.csv"), ("transfer", "results/data/transfer_records.csv")):
    if not os.path.exists(path): print(f"\n[{name}] {path} not found - run the compute cell first"); continue
    sel = pd.read_csv(path).rename(columns={"seq": "sequence", "structure": "secondary_structure"})
    sel = describe(sel)
    print(f"\n================ SELECTED {name.upper()} SET: {len(sel)} RNAs ================")
    fs = family_summary(sel); display(fs); fs.to_csv(f"{OUT}/selected_{name}_family_summary.csv")
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    sel.boxplot("n_nt", by="family", ax=ax[0]); ax[0].set_title("length (nt)")
    sel.boxplot("paired_frac", by="family", ax=ax[1]); ax[1].set_title("fraction paired")
    ax[2].scatter(sel.n_nt, sel.n_pairs, c=pd.factorize(sel.family)[0], cmap="tab10", s=12)
    ax[2].set_xlabel("length"); ax[2].set_ylabel("base pairs"); ax[2].set_title("pairs vs length")
    plt.suptitle(f"selected {name} set"); plt.tight_layout(); plt.savefig(f"{OUT}/selected_{name}.png", dpi=150); plt.show()
print("\nSaved tables and figures in", OUT)
