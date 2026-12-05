"""
STEP 3: BUILD A MATCHED BACKGROUND SET

This builds control SNPs for the Q1 candidates, matched on MAF and distance
to the nearest protein-coding gene TSS.

Processing
  a. Keep candidate rows with PIP >= 0.01.
  b. Build a pool of common, SNV, non-MHC SNPs outside candidate loci.
  c. Assign MAF and TSS-distance bins to candidates and pool SNPs.
  d. Draw 7 controls per candidate from matching MAF/TSS bins.
  e. Resolve controls through the shared Step 2 MyVariant cache.
  f. Keep 5 resolved controls per candidate and save a balance summary.

Outputs
  background_hg38.csv     matched control SNPs in GRCh38
  candidates_matched.csv  candidates and their control counts
  step3_balance.csv       candidate/control balance summary

"""

import gzip
import importlib.util
import os

import numpy as np
import pandas as pd
import requests



ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
RAW = os.path.join(ROOT, "data", "raw")
INTERIM = os.path.join(ROOT, "data", "interim")

CANDIDATES_HG38 = os.path.join(INTERIM, "candidates_hg38.csv")   # Step 2
CANDIDATES_ALL = os.path.join(INTERIM, "candidates.csv")         # Step 1
SCZ_SUMSTATS = os.path.join(
    RAW, "PGC3_SCZ_wave3.core.autosome.public.v3.vcf.tsv.gz")
GTF = os.path.join(RAW, "gencode.v46lift37.basic.annotation.gtf.gz")
GTF_URL = ("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/"
           "release_46/GRCh37_mapping/gencode.v46lift37.basic.annotation.gtf.gz")

OUT_BACKGROUND = os.path.join(INTERIM, "background_hg38.csv")
OUT_CANDIDATES = os.path.join(INTERIM, "candidates_matched.csv")
OUT_BALANCE = os.path.join(INTERIM, "step3_balance.csv")

MIN_PIP = 0.01                 # candidates used in Q1
CONTROLS_PER_CANDIDATE = 5     # kept per candidate
DRAW_PER_CANDIDATE = 7         # drawn per candidate (spares for failures)
MIN_MAF = 0.01                 # "common" cutoff for the pool
LOCUS_BUFFER = 1_000_000       # pool SNPs must be > 1 Mb from any locus
MHC_CHR, MHC_START, MHC_END = 6, 25_000_000, 34_000_000
SEED = 2026

MAF_EDGES = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
# Log-spaced distance bins. Four wide bins (<1, 1-10, 10-100, >=100 kb)
# matched the share near genes but left controls ~20 kb further out inside
# the wide bins; finer bins keep the whole distribution aligned.
TSS_EDGES = [0, 1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000,
             500_000, np.inf]
TSS_LABELS = ["<1kb", "1-5kb", "5-10kb", "10-25kb", "25-50kb", "50-100kb",
              "100-250kb", "250-500kb", ">=500kb"]



_spec = importlib.util.spec_from_file_location(
    "step2", os.path.join(SRC, "02_resolve_coords.py"))
step2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step2)



def read_sumstats_header(path):
    """Return (lines to skip, column names) for a PGC .vcf.tsv.gz file.
    Same logic as Step 1: skip '##' lines; the header may start with '#'."""
    with gzip.open(path, "rt") as fh:
        for i, line in enumerate(fh):
            if line.startswith("##"):
                continue
            return i + 1, line.lstrip("#").rstrip("\n").split("\t")
    raise ValueError(f"No header line found in {path}")


def merged_intervals(starts, ends):
    """Merge overlapping [start, end] intervals; returns two sorted arrays."""
    order = np.argsort(starts)
    s, e = np.asarray(starts)[order], np.asarray(ends)[order]
    out_s, out_e = [s[0]], [e[0]]
    for a, b in zip(s[1:], e[1:]):
        if a <= out_e[-1]:
            out_e[-1] = max(out_e[-1], b)     # overlaps: extend
        else:
            out_s.append(a)
            out_e.append(b)
    return np.array(out_s), np.array(out_e)


def in_intervals(pos, starts, ends):
    """True for each position inside any of the sorted, merged intervals."""
    idx = np.searchsorted(starts, pos, side="right") - 1
    ok = idx >= 0
    result = np.zeros(len(pos), dtype=bool)
    result[ok] = pos[ok] <= ends[idx[ok]]
    return result



def load_tss():
    """Return {chromosome (int): sorted array of TSS positions} from GENCODE.

    A gene's TSS is its start on the + strand and its end on the - strand.
    Only protein-coding genes are used.
    """
    if not os.path.exists(GTF):
        with requests.get(GTF_URL, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(GTF, "wb") as fh:
                for block in r.iter_content(1 << 20):
                    fh.write(block)

    tss = {}
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "gene" or 'gene_type "protein_coding"' not in f[8]:
                continue
            chrom = f[0].replace("chr", "")
            if not chrom.isdigit():
                continue                       # autosomes only, like the GWAS
            pos = int(f[3]) if f[6] == "+" else int(f[4])
            tss.setdefault(int(chrom), []).append(pos)
    tss = {c: np.sort(np.array(v)) for c, v in tss.items()}
    return tss


def tss_distance(chrom, pos, tss):
    """Distance (bp) from each SNP to the nearest TSS on its chromosome."""
    dist = np.full(len(pos), np.nan)
    for c in np.unique(chrom):
        m = chrom == c
        t = tss.get(int(c))
        if t is None:
            continue
        p = pos[m]
        i = np.clip(np.searchsorted(t, p), 1, len(t) - 1)
        dist[m] = np.minimum(np.abs(p - t[i - 1]), np.abs(t[i] - p))
    return dist


def add_bins(df):
    """Add maf_bin and tss_bin columns (and drop rows outside the bins)."""
    df = df.copy()
    # MAF of exactly 0.5 would fall off the last bin's open edge, so cap it
    # just below 0.5 (it belongs in the 0.45-0.50 bin).
    df["maf_bin"] = pd.cut(df["maf"].clip(upper=0.4999), MAF_EDGES,
                           right=False).astype(str)
    df["tss_bin"] = pd.cut(df["tss_dist"], TSS_EDGES, right=False,
                           labels=TSS_LABELS).astype(str)
    return df[(df["maf"] >= MIN_MAF) & df["tss_dist"].notna()]



def load_pool_and_maf(exclude, wanted_rsids):
    """Read the SCZ core summary statistics once, in chunks.

    Returns:
      pool : common SNV rs IDs outside excluded regions
             (rsid, chr, pos_hg19, a1, a2, maf)
      maf  : MAF for every rs ID in `wanted_rsids` (candidates' frequencies)
    """
    skip, names = read_sumstats_header(SCZ_SUMSTATS)

    def pick(options):
        for o in options:
            if o in names:
                return o
        raise KeyError(f"None of {options} in sumstats columns {names}")

    c_chr, c_id, c_pos = pick(["CHROM", "CHR"]), pick(["ID", "SNP"]), pick(["POS", "BP"])
    c_a1, c_a2, c_f = pick(["A1"]), pick(["A2"]), pick(["FCON", "FRQ_U", "EAF"])

    pool_parts, maf_parts = [], []
    for chunk in pd.read_csv(SCZ_SUMSTATS, sep="\t", skiprows=skip,
                             header=None, names=names,
                             usecols=[c_chr, c_id, c_pos, c_a1, c_a2, c_f],
                             dtype={c_id: str, c_a1: str, c_a2: str},
                             chunksize=1_000_000):
        chunk = chunk.rename(columns={c_chr: "chr", c_id: "rsid", c_pos: "pos_hg19",
                                      c_a1: "a1", c_a2: "a2", c_f: "freq"})
        chunk["chr"] = pd.to_numeric(chunk["chr"], errors="coerce")
        chunk = chunk.dropna(subset=["chr", "pos_hg19", "freq"])
        chunk["chr"] = chunk["chr"].astype(int)
        chunk["maf"] = np.minimum(chunk["freq"], 1 - chunk["freq"])

        # MAF for candidates (BD and SCZ), whatever region they are in.
        maf_parts.append(chunk.loc[chunk["rsid"].isin(wanted_rsids),
                                   ["rsid", "maf"]])

        # Pool filters: rs ID, SNV, common.
        keep = (chunk["rsid"].str.match(r"^rs\d+$")
                & chunk["a1"].str.fullmatch(r"[ACGT]")
                & chunk["a2"].str.fullmatch(r"[ACGT]")
                & (chunk["maf"] >= MIN_MAF))
        chunk = chunk[keep]

        # Pool filter: not near any locus, not in the MHC.
        bad = np.zeros(len(chunk), dtype=bool)
        for c, (s, e) in exclude.items():
            m = (chunk["chr"] == c).to_numpy()
            bad[m] = in_intervals(chunk.loc[m, "pos_hg19"].to_numpy(), s, e)
        mhc = ((chunk["chr"] == MHC_CHR)
               & chunk["pos_hg19"].between(MHC_START, MHC_END)).to_numpy()
        pool_parts.append(chunk[~bad & ~mhc][["rsid", "chr", "pos_hg19",
                                              "a1", "a2", "maf"]])

    pool = pd.concat(pool_parts, ignore_index=True).drop_duplicates("rsid")
    maf = pd.concat(maf_parts).drop_duplicates("rsid").set_index("rsid")["maf"]
    return pool, maf


def build_exclusion():
    """Regions no control may come from: every Step 1 locus +/- 1 Mb.
    Uses Step 1's table (all PIPs, both disorders) so whole loci are covered."""
    loci = pd.read_csv(CANDIDATES_ALL)
    span = loci.groupby(["chr", "locus_id"])["pos_hg19"].agg(["min", "max"])
    exclude = {}
    for c, g in span.groupby(level=0):
        exclude[int(c)] = merged_intervals(
            (g["min"] - LOCUS_BUFFER).clip(lower=0).to_numpy(),
            (g["max"] + LOCUS_BUFFER).to_numpy())
    return exclude



def draw_controls(cands, pool, rng):
    """For each candidate, draw DRAW_PER_CANDIDATE pool SNPs from its
    (maf_bin, tss_bin) cell, without replacement across all candidates."""
    draws = []
    pool_cells = dict(tuple(pool.groupby(["maf_bin", "tss_bin"])))
    for cell, group in cands.groupby(["maf_bin", "tss_bin"]):
        need = len(group) * DRAW_PER_CANDIDATE
        available = pool_cells.get(cell)
        if available is None or len(available) == 0:
            continue
        replace = len(available) < need
        picked = available.iloc[rng.choice(len(available), size=need,
                                           replace=replace)].copy()
        # Hand out the picked SNPs in order: candidate 1 gets the first 7...
        picked["disorder"] = np.repeat(group["disorder"].to_numpy(),
                                       DRAW_PER_CANDIDATE)
        picked["matched_rsid"] = np.repeat(group["rsid"].to_numpy(),
                                           DRAW_PER_CANDIDATE)
        picked["draw_rank"] = np.tile(np.arange(DRAW_PER_CANDIDATE),
                                      len(group))
        draws.append(picked)
    return pd.concat(draws, ignore_index=True)



def main():
    rng = np.random.default_rng(SEED)

    # a. Q1 candidates: PIP >= 0.01, one row per (disorder, rsid).
    cands = pd.read_csv(CANDIDATES_HG38)
    cands = (cands[cands["pip"] >= MIN_PIP]
             .drop_duplicates(["disorder", "rsid"])
             [["disorder", "rsid", "chr", "pos_hg19", "pip"]])

    # b. Pool + candidate MAF, from one pass over the summary statistics.
    exclude = build_exclusion()
    pool, maf = load_pool_and_maf(exclude, set(cands["rsid"]))

    # c. Matching features for candidates and pool.
    tss = load_tss()
    cands["maf"] = cands["rsid"].map(maf)
    cands["tss_dist"] = tss_distance(cands["chr"].to_numpy(),
                                     cands["pos_hg19"].to_numpy(), tss)
    pool["tss_dist"] = tss_distance(pool["chr"].to_numpy(),
                                    pool["pos_hg19"].to_numpy(), tss)
    cands_b = add_bins(cands)
    pool = add_bins(pool)

    # d. Draw controls.
    draws = draw_controls(cands_b, pool, rng)

    # e. GRCh38 + allele orientation with Step 2's code and cache.
    #    Step 2's orient() expects these columns, so fill them in.
    draws["locus_id"] = "BG_" + draws["matched_rsid"]
    draws["cs_id"] = draws["draw_rank"].astype(str)
    draws["chr"] = draws["chr"].astype(str)
    draws["z"] = np.nan                       # controls have no GWAS signal
    hits = step2.lookup_hg38(sorted(draws["rsid"].unique()))
    resolved, _ = step2.orient(draws, hits)

    # Keep the first 5 resolved controls per candidate, in draw order.
    resolved = (resolved.sort_values(["disorder", "matched_rsid", "draw_rank"])
                .groupby(["disorder", "matched_rsid"])
                .head(CONTROLS_PER_CANDIDATE))
    background = resolved[["disorder", "matched_rsid", "rsid", "chr",
                           "pos_hg19", "pos_hg38", "ref", "alt",
                           "palindromic", "maf", "maf_bin", "tss_dist",
                           "tss_bin", "variant_id"]]

    # How many controls each candidate ended up with.
    n = background.groupby(["disorder", "matched_rsid"]).size()
    cands_b = cands_b.copy()
    cands_b["n_controls"] = [n.get((d, r), 0) for d, r in
                             zip(cands_b["disorder"], cands_b["rsid"])]

    # f. Balance check: medians and means should be close per disorder.
    both = pd.concat([cands_b.assign(set="candidates"),
                      background.assign(set="controls")])
    balance = both.groupby(["disorder", "set"]).agg(
        n=("rsid", "size"),
        maf_mean=("maf", "mean"),
        maf_median=("maf", "median"),
        tss_median_kb=("tss_dist", lambda x: x.median() / 1000),
        tss_q25_kb=("tss_dist", lambda x: x.quantile(0.25) / 1000),
        tss_q75_kb=("tss_dist", lambda x: x.quantile(0.75) / 1000),
        share_tss_lt_10kb=("tss_dist", lambda x: (x < 10_000).mean()))

    background.to_csv(OUT_BACKGROUND, index=False)
    cands_b.to_csv(OUT_CANDIDATES, index=False)
    balance.to_csv(OUT_BALANCE)


if __name__ == "__main__":
    main()
