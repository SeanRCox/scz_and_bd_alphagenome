"""
STEP 4: SCORE VARIANTS WITH THE ALPHAGENOME ATLAS

This scores every candidate and control variant and reduces the Atlas output
to mean, maximum and brain-region metrics.

Processing
  a. Collect unique candidate and control variant IDs.
  b. Query DNASE, ATAC, RNA_SEQ, SPLICE_SITE_USAGE and AVI_SCORE in batches.
  c. Group brain tracks by biosample and exclude non-neural tissue tracks.
  d. Reduce each scorer to calibrated quantile metrics.
  e. Save AVI feature importance for Q2 positives and validated SNPs.

Outputs
  atlas_scores.csv            one row per variant
  atlas_scores_partial.csv    resumable batch output
  brain_tracks.csv            included brain tracks and groups
  avi_feature_importance.csv  feature importance for selected variants

"""

import gzip
import os
import time

import numpy as np
import pandas as pd
import requests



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
    return np.asarray(ad.X, dtype=float)


def variant_keys(ad):
    """The variant each row belongs to, as 'chr:pos:REF>ALT' strings."""
    col = find_column(ad.obs, ["variant"])
    if col is None:
        raise KeyError(f"No variant column in .obs: {list(ad.obs.columns)}")
    return ad.obs[col].astype(str).to_numpy()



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



def load_gene_tss():
    """{gene_id without version: TSS} and {gene_name: TSS}, GRCh38."""
    if not os.path.exists(GTF38):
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
        except Exception:                           # noqa: BLE001
            wait = 30 * (attempt + 1)
            time.sleep(wait)
    raise RuntimeError("Atlas failed repeatedly; rerun later (finished "
                       "batches are saved and will be skipped).")



def main(client=None):
    if client is None:
        from alphagenome.atlas import atlas
        client = atlas.create(os.environ["ALPHAGENOME_API_KEY"])

    # a. Every unique variant (candidates at all PIPs + controls).
    cands = pd.read_csv(CANDIDATES)
    bg = pd.read_csv(BACKGROUND)
    all_ids = sorted(set(cands["variant_id"]) | set(bg["variant_id"]))

    # Resume: skip variants already in the partial file.
    done = set()
    if os.path.exists(PARTIAL) and not RESET:
        done = set(pd.read_csv(PARTIAL, usecols=["variant_id"])["variant_id"])
    elif os.path.exists(PARTIAL):
        os.remove(PARTIAL)
    todo = [v for v in all_ids if v not in done]

    gene_tss = load_gene_tss()
    override = load_override()
    track_tables = {}
    scorer_list = list(SCORERS.values()) + [AVI]

    for start in range(0, len(todo), BATCH_SIZE):
        batch = todo[start:start + BATCH_SIZE]
        res = query_with_retry(client, to_variants(batch), scorer_list)

        parts = []
        for mod, scorer in SCORERS.items():
            ad = res[scorer]
            groups, names = track_groups(ad.var, override)
            if mod not in track_tables:          # record the track list once
                track_tables[mod] = pd.DataFrame(
                    {"scorer": scorer, "track": ad.var_names.astype(str),
                     "biosample": names, "group": groups})
            parts.append(reduce_scorer(mod, ad, groups, gene_tss))

        avi = res[AVI]
        parts.append(reduce_avi(avi))

        table = pd.concat(parts, axis=1).reindex(batch)
        table.index.name = "variant_id"
        table.reset_index().to_csv(PARTIAL, mode="a", index=False,
                                   header=not os.path.exists(PARTIAL))

    if track_tables:
        pd.concat(track_tables.values()).dropna(subset=["group"]).to_csv(
            OUT_TRACKS, index=False)

    # Final table: one row per variant, in a fixed order.
    scores = (pd.read_csv(PARTIAL).drop_duplicates("variant_id")
                .set_index("variant_id").reindex(all_ids))
    scores.index.name = "variant_id"
    scores.reset_index().to_csv(OUT_SCORES, index=False)

    # f. AVI feature importance for a small set (positives + validated SNPs).
    small = cands.loc[(cands["label"] == "positive")
                      | cands["rsid"].isin(VALIDATED), "variant_id"].unique()
    fi = query_with_retry(client, to_variants(list(small)), [AVI_FEATURES])
    ad = fi[AVI_FEATURES]
    long = pd.DataFrame(np.asarray(ad.X, dtype=float),
                        columns=[str(c) for c in ad.var_names],
                        index=variant_keys(ad))
    long.index.name = "variant_id"
    long = long.reset_index().melt(id_vars="variant_id", var_name="feature",
                                   value_name="value")
    long.to_csv(OUT_AVI_FEAT, index=False)


if __name__ == "__main__":
    main()
