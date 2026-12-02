"""
===============================================================================
STEP 4: SCORE EVERY VARIANT WITH THE ALPHAGENOME ATLAS
===============================================================================

Why this step exists
--------------------
Q1-Q3 compare AlphaGenome's predicted effects across SNPs. This step asks
the Atlas for those predictions once, for every candidate (Step 2) and
every control (Step 3), and reduces them to a few numbers per variant.

What this script does
---------------------
  a. Collects every unique variant_id ("chr7:2029867:G>A", GRCh38) from
     candidates_hg38.csv (all PIPs: Q2 needs every credible-set SNP) and
     background_hg38.csv.
  b. Queries the Atlas in batches of BATCH_SIZE variants with five scorers:
       DNASE, ATAC          chromatin accessibility (501 bp around the SNP)
       RNA_SEQ              expression of each nearby gene (one row per gene)
       SPLICE_SITE_USAGE    splice-site usage change (one row per gene)
       AVI_SCORE            AlphaGenome Variant Impact, one overall score
     After each batch the reduced scores are appended to a partial file,
     so a crash or quota stop never loses finished work: rerunning the
     script skips variants that are already done.
  c. Brain tracks. Every Atlas track is one experiment in one biosample
     (cell type or tissue). Tracks are assigned to a group by keywords in
     the biosample name:
       neuron      : "neuron"
       glia        : astrocyte, oligodendrocyte, microglia
       progenitor  : stem cell, progenitor, "neural cell", neuroepithelial,
                     radial glia
       tissue      : brain, cortex, cerebellum, hippocampus, caudate,
                     putamen, accumbens, substantia nigra, hypothalamus,
                     amygdala, thalamus
     and dropped if the name mentions non-neural cells that live in the
     brain (vasculature, smooth muscle, endothelial, pericyte, neural
     crest, fibroblast, meninges). The final track list is saved to
     brain_tracks.csv for review. To change it, create
     data/interim/brain_biosamples_override.csv with columns
     `biosample,group` (group = neuron/glia/progenitor/tissue/exclude)
     and rerun with RESET=True below.
  d. Reduces each scorer to numbers per variant, using the calibrated
     QUANTILE scores (comparable across tracks and scorers), with sign
     removed (|q|) unless the column says "signed":
       <mod>_mean        mean |q| over all brain tracks   (PRIMARY score)
       <mod>_max         max  |q| over all brain tracks   (sensitivity)
       <mod>_signed      mean signed q over brain tracks  (direction;
                         + = ALT increases the signal, for DNASE/ATAC/RNA)
       <mod>_neuron, <mod>_glia, <mod>_progenitor, <mod>_tissue
                         mean |q| within each group (for Q3)
     where <mod> is dnase, atac, rna, splice.
     Gene-level scorers need one gene per variant:
       RNA_SEQ           the gene whose TSS is NEAREST the variant
                         (GENCODE v46, GRCh38, the annotation the Atlas
                         uses). The chosen gene is saved in rna_gene.
       SPLICE_SITE_USAGE the largest value over the genes returned
                         (splicing only changes in genes the SNP sits in;
                         a variant with no gene nearby stays empty, NOT 0).
  e. AVI: every column the Atlas returns is kept, prefixed avi_ (the
     script prints the layout on the first batch).
  f. AVI feature importance (which inputs drove each AVI score) is pulled
     separately for a small set: Q2 positives (PIP >= 0.5) and the three
     CRISPRi-supported SCZ SNPs. Saved in long format.

Outputs (<repo>/data/interim/)
  atlas_scores.csv          one row per variant_id, columns above
  atlas_scores_partial.csv  running file used for resuming (can delete
                            once atlas_scores.csv exists)
  brain_tracks.csv          every track kept, with its biosample and group
  avi_feature_importance.csv  variant_id, feature, value (small set)

Inputs
  data/interim/candidates_hg38.csv, data/interim/background_hg38.csv
  data/raw/gencode.v46.basic.annotation.gtf.gz  (downloaded on first run)
  ALPHAGENOME_API_KEY environment variable

Requirements:  pip install alphagenome pandas numpy requests
Run (from anywhere):  python src/04_score_atlas.py
===============================================================================
"""

import gzip
import os
import time

import numpy as np
import pandas as pd
import requests


# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
INTERIM = os.path.join(ROOT, "data", "interim")

CANDIDATES = os.path.join(INTERIM, "candidates_hg38.csv")
BACKGROUND = os.path.join(INTERIM, "background_hg38.csv")
OUT_SCORES = os.path.join(INTERIM, "atlas_scores.csv")
PARTIAL = os.path.join(INTERIM, "atlas_scores_partial.csv")
OUT_TRACKS = os.path.join(INTERIM, "brain_tracks.csv")
OUT_AVI_FEAT = os.path.join(INTERIM, "avi_feature_importance.csv")
OVERRIDE = os.path.join(INTERIM, "brain_biosamples_override.csv")

GTF38 = os.path.join(RAW, "gencode.v46.basic.annotation.gtf.gz")
GTF38_URL = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
             "release_46/gencode.v46.basic.annotation.gtf.gz")

BATCH_SIZE = 500      # variants per Atlas call
RESET = False         # True = ignore the partial file and score everything again

# Our short name -> Atlas scorer name.
SCORERS = {"dnase": "DNASE", "atac": "ATAC", "rna": "RNA_SEQ",
           "splice": "SPLICE_SITE_USAGE"}
AVI = "AVI_SCORE"
AVI_FEATURES = "AVI_SCORE_FEATURE_IMPORTANCE"

# CRISPRi-supported SCZ SNPs (Schizophrenia Risk Variants preprint).
VALIDATED = ["rs72694957", "rs3815563", "rs7853605"]

# Biosample-name keywords. Order matters: the first group that matches wins,
# and EXCLUDE is checked before everything else.
EXCLUDE_WORDS = ["vasculature", "smooth muscle", "endothelial", "pericyte",
                 "crest", "fibroblast", "mening"]
GROUP_WORDS = {
    "progenitor": ["stem cell", "progenitor", "neural cell", "neuroepithel",
                   "radial glia"],
    "neuron": ["neuron"],
    "glia": ["astrocyte", "oligodendrocyte", "microglia"],
    "tissue": ["brain", "cortex", "cerebell", "hippocamp", "caudate",
               "putamen", "accumbens", "substantia nigra", "hypothalam",
               "amygdala", "thalamus"],
}
GROUPS = ["neuron", "glia", "progenitor", "tissue"]


# ---------------------------------------------------------------------------
# Helpers: AnnData columns (names are found, not assumed)
# ---------------------------------------------------------------------------

def find_column(df, must_contain, prefer=None):
    """Return the first column whose lower-case name contains every word in
    `must_contain`; `prefer` (exact name) wins if present. None if absent."""
    if prefer and prefer in df.columns:
        return prefer
    for col in df.columns:
        if all(w in col.lower() for w in must_contain):
            return col
    return None


def score_matrix(ad):
    """Calibrated quantile scores if the Atlas sent them, else raw scores."""
    if "quantiles" in ad.layers:
        return np.asarray(ad.layers["quantiles"], dtype=float)
    print("    WARNING: no 'quantiles' layer; using raw scores")
    return np.asarray(ad.X, dtype=float)


def variant_keys(ad):
    """The variant each row belongs to, as 'chr:pos:REF>ALT' strings."""
    col = find_column(ad.obs, ["variant"])
    if col is None:
        raise KeyError(f"No variant column in .obs: {list(ad.obs.columns)}")
    return ad.obs[col].astype(str).to_numpy()


# ---------------------------------------------------------------------------
# c. Brain track groups
# ---------------------------------------------------------------------------

def load_override():
    if os.path.exists(OVERRIDE):
        o = pd.read_csv(OVERRIDE)
        return dict(zip(o["biosample"].str.lower(), o["group"]))
    return {}


def track_groups(var, override):
    """Group label per track (neuron/glia/progenitor/tissue) or None."""
    bcol = find_column(var, ["biosample", "name"]) or find_column(var, ["biosample"])
    if bcol is not None:
        names = var[bcol].astype(str).str.lower()
    else:  # fall back to all metadata text joined together
        names = var.astype(str).agg(" ".join, axis=1).str.lower()

    groups = []
    for name in names:
        if name in override:
            g = override[name]
            groups.append(None if g == "exclude" else g)
            continue
        if any(w in name for w in EXCLUDE_WORDS):
            groups.append(None)
            continue
        groups.append(next((g for g, words in GROUP_WORDS.items()
                            if any(w in name for w in words)), None))
    return np.array(groups, dtype=object), names.to_numpy()


# ---------------------------------------------------------------------------
# d. Nearest gene for RNA_SEQ (GENCODE v46, GRCh38)
# ---------------------------------------------------------------------------

def load_gene_tss():
    """{gene_id without version: TSS} and {gene_name: TSS}, GRCh38."""
    if not os.path.exists(GTF38):
        print(f"  downloading {GTF38_URL}")
        with requests.get(GTF38_URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(GTF38, "wb") as fh:
                for block in r.iter_content(1 << 20):
                    fh.write(block)
    by_id, by_name = {}, {}
    with gzip.open(GTF38, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "gene":
                continue
            tss = int(f[3]) if f[6] == "+" else int(f[4])
            attrs = f[8]
            gid = attrs.split('gene_id "', 1)[1].split('"', 1)[0].split(".")[0]
            gname = attrs.split('gene_name "', 1)[1].split('"', 1)[0]
            by_id[gid] = tss
            by_name[gname] = tss
    return by_id, by_name


def nearest_gene_rows(ad, keys, tss_by_id, tss_by_name):
    """Row index of the nearest-TSS gene for each variant (RNA_SEQ)."""
    id_col = find_column(ad.obs, ["gene", "id"])
    name_col = find_column(ad.obs, ["gene", "name"])
    if id_col is None and name_col is None:
        raise KeyError(f"No gene column in RNA_SEQ .obs: "
                       f"{list(ad.obs.columns)}")
    if id_col is not None:
        ids = ad.obs[id_col].astype(str).str.split(".").str[0]
        tss = ids.map(tss_by_id)
        genes = ad.obs[id_col].astype(str)
    else:
        tss = ad.obs[name_col].astype(str).map(tss_by_name)
        genes = ad.obs[name_col].astype(str)
    pos = pd.Series(keys).str.split(":").str[1].astype(int)
    dist = (tss.to_numpy() - pos.to_numpy())
    frame = pd.DataFrame({"key": keys, "dist": np.abs(dist),
                          "gene": genes.to_numpy()})
    frame = frame.dropna(subset=["dist"])
    best = frame.loc[frame.groupby("key")["dist"].idxmin()]
    return best.index.to_numpy(), best["gene"].to_numpy()


# ---------------------------------------------------------------------------
# d. Reduce one scorer's AnnData to per-variant columns
# ---------------------------------------------------------------------------

def reduce_scorer(mod, ad, groups, gene_tss=None):
    """Return a DataFrame indexed by variant_id with <mod>_* columns."""
    q = score_matrix(ad)
    keys = variant_keys(ad)
    brain = groups != None  # noqa: E711  (element-wise test on object array)

    extra = {}
    if mod == "rna":
        # Keep one row per variant: the nearest gene.
        rows, genes = nearest_gene_rows(ad, keys, *gene_tss)
        q, keys = q[rows], keys[rows]
        extra["rna_gene"] = genes

    # Per-row statistics over the brain tracks (and each group).
    with np.errstate(all="ignore"):
        stats = {f"{mod}_mean": np.nanmean(np.abs(q[:, brain]), axis=1),
                 f"{mod}_max": np.nanmax(np.abs(q[:, brain]), axis=1),
                 f"{mod}_signed": np.nanmean(q[:, brain], axis=1)}
        for g in GROUPS:
            m = groups == g
            stats[f"{mod}_{g}"] = (np.nanmean(np.abs(q[:, m]), axis=1)
                                   if m.any() else np.full(len(q), np.nan))
    out = pd.DataFrame(stats, index=keys)
    for k, v in extra.items():
        out[k] = v

    # Several rows per variant left (SPLICE: one per gene) -> keep the row
    # with the largest brain mean, i.e. the most affected gene.
    if out.index.duplicated().any():
        out = (out.reset_index().rename(columns={"index": "variant_id"})
                  .sort_values(f"{mod}_mean", ascending=False, na_position="last")
                  .drop_duplicates("variant_id").set_index("variant_id"))
    out.index.name = "variant_id"
    return out


def reduce_avi(ad):
    """Keep every AVI column the Atlas returns, as avi_<column>.
    Quantiles (if present) are stored as avi_q_<column>."""
    keys = variant_keys(ad)
    names = [str(c) for c in ad.var_names]
    out = pd.DataFrame(np.asarray(ad.X, dtype=float),
                       columns=[f"avi_{c}" for c in names], index=keys)
    if "quantiles" in ad.layers:
        qv = pd.DataFrame(np.asarray(ad.layers["quantiles"], dtype=float),
                          columns=[f"avi_q_{c}" for c in names], index=keys)
        out = out.join(qv)
    out = out[~out.index.duplicated()]
    out.index.name = "variant_id"
    return out


# ---------------------------------------------------------------------------
# b. Atlas calls
# ---------------------------------------------------------------------------

def to_variants(variant_ids):
    """'chr7:2029867:G>A' -> alphagenome genome.Variant objects."""
    from alphagenome.data import genome
    out = []
    for v in variant_ids:
        chrom, pos, change = v.split(":")
        ref, alt = change.split(">")
        out.append(genome.Variant(chromosome=chrom, position=int(pos),
                                  reference_bases=ref, alternate_bases=alt))
    return out


def query_with_retry(client, variants, scorers, tries=4):
    """Call the Atlas, waiting longer after each failure (quota, network)."""
    for attempt in range(tries):
        try:
            return client.query_variants(variants, requested_scorers=scorers)
        except Exception as e:                      # noqa: BLE001
            wait = 30 * (attempt + 1)
            print(f"    Atlas call failed ({type(e).__name__}: {e}); "
                  f"retrying in {wait} s")
            time.sleep(wait)
    raise RuntimeError("Atlas failed repeatedly; rerun later (finished "
                       "batches are saved and will be skipped).")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main(client=None):
    print("\n=== Step 4: AlphaGenome Atlas scores ===")
    if client is None:
        from alphagenome.atlas import atlas
        client = atlas.create(os.environ["ALPHAGENOME_API_KEY"])

    # a. Every unique variant (candidates at all PIPs + controls).
    cands = pd.read_csv(CANDIDATES)
    bg = pd.read_csv(BACKGROUND)
    all_ids = sorted(set(cands["variant_id"]) | set(bg["variant_id"]))
    print(f"  variants to score: {len(all_ids):,} "
          f"({cands['variant_id'].nunique():,} candidates, "
          f"{bg['variant_id'].nunique():,} controls)")

    # Resume: skip variants already in the partial file.
    done = set()
    if os.path.exists(PARTIAL) and not RESET:
        done = set(pd.read_csv(PARTIAL, usecols=["variant_id"])["variant_id"])
    elif os.path.exists(PARTIAL):
        os.remove(PARTIAL)
    todo = [v for v in all_ids if v not in done]
    print(f"  already scored: {len(done):,}; to score now: {len(todo):,}")

    gene_tss = load_gene_tss()
    override = load_override()
    track_tables = {}
    scorer_list = list(SCORERS.values()) + [AVI]

    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        t0 = time.time()
        res = query_with_retry(client, to_variants(batch), scorer_list)

        parts = []
        for mod, scorer in SCORERS.items():
            ad = res[scorer]
            groups, names = track_groups(ad.var, override)
            if mod not in track_tables:          # record the track list once
                track_tables[mod] = pd.DataFrame(
                    {"scorer": scorer, "track": ad.var_names.astype(str),
                     "biosample": names, "group": groups})
                kept = track_tables[mod].dropna(subset=["group"])
                print(f"  {scorer}: {len(kept)} brain tracks of {len(groups)} "
                      f"({kept['group'].value_counts().to_dict()})")
            parts.append(reduce_scorer(mod, ad, groups, gene_tss))

        avi = res[AVI]
        if start == 0:
            print(f"  AVI layout: layers={list(avi.layers)}, "
                  f"columns={list(avi.var_names)[:10]}")
        parts.append(reduce_avi(avi))

        table = pd.concat(parts, axis=1).reindex(batch)
        table.index.name = "variant_id"
        table.reset_index().to_csv(PARTIAL, mode="a", index=False,
                                   header=not os.path.exists(PARTIAL))
        print(f"  batch {start // BATCH_SIZE + 1}/"
              f"{-(-len(todo) // BATCH_SIZE)}: {len(batch)} variants "
              f"in {time.time() - t0:.0f} s")

    if track_tables:
        pd.concat(track_tables.values()).dropna(subset=["group"]).to_csv(
            OUT_TRACKS, index=False)

    # Final table: one row per variant, in a fixed order.
    scores = (pd.read_csv(PARTIAL).drop_duplicates("variant_id")
                .set_index("variant_id").reindex(all_ids))
    scores.index.name = "variant_id"
    scores.reset_index().to_csv(OUT_SCORES, index=False)

    # Coverage check: share of variants with a value for each primary score.
    print("\n  Coverage (share of variants with a score):")
    for mod in SCORERS:
        print(f"    {mod:7s} {scores[f'{mod}_mean'].notna().mean():.1%}")

    # f. AVI feature importance for a small set (positives + validated SNPs).
    small = cands.loc[(cands["label"] == "positive")
                      | cands["rsid"].isin(VALIDATED), "variant_id"].unique()
    print(f"\n  AVI feature importance for {len(small)} variants")
    fi = query_with_retry(client, to_variants(list(small)), [AVI_FEATURES])
    ad = fi[AVI_FEATURES]
    long = pd.DataFrame(np.asarray(ad.X, dtype=float),
                        columns=[str(c) for c in ad.var_names],
                        index=variant_keys(ad))
    long.index.name = "variant_id"
    long = long.reset_index().melt(id_vars="variant_id", var_name="feature",
                                   value_name="value")
    long.to_csv(OUT_AVI_FEAT, index=False)

    print(f"\nSaved {OUT_SCORES}")


if __name__ == "__main__":
    main()