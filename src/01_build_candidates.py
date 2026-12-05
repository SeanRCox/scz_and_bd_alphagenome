"""
STEP 1: BUILD THE CANDIDATE VARIANT TABLES (BD and SCZ)

This turns the two published SuSiE fine-mapping results into two tables with
the same columns.

Inputs
  1. SCZ fine-mapping: Mawson et al. 2026 (medRxiv), Supplementary Table 4
     (media-4.xlsx). SuSiE, in-sample LD, 95% credible sets.
  2. SCZ GWAS summary statistics: PGC3 SCZ "core" dataset
     (PGC3_SCZ_wave3.core.autosome.public.v3.vcf.tsv.gz, Figshare
     10.6084/m9.figshare.19426775).
  3. BD fine-mapping: Koromina et al. 2025, Figshare file
     Mullins_dentist_2021_only_susie_insampleLD_windows.merged.csv.
     SuSiE, in-sample LD.

Processing, applied identically to both disorders
  a. Load and rename columns to one shared schema.
  b. Drop junk rows
  c. Keep credible-set members only
  d. Deduplicate to one row per (locus, credible set, rsid).
  e. Drop SNPs without an rs ID.
  f. Drop the extended MHC region: its LD is too
     complex for fine-mapping to be trusted.
  g. SCZ only: attach A1/A2 and effect direction from the GWAS summary
     statistics by rs ID. SNPs not found there are dropped.
  h. Keep SNVs only (A1 and A2 each a single base): the AlphaGenome Atlas
     scores SNVs.
  i. Label each SNP for Q2: positive = PIP >= 0.5, negative = PIP < 0.01,
     everything in between = unlabelled.

Shared output columns
  disorder   BD or SCZ
  locus_id   disorder-prefixed locus name (e.g. SCZ_002, BD_rs10043984)
  cs_id      credible-set ID within the locus
  rsid       dbSNP ID
  chr        chromosome (integer)
  pos_hg19   base-pair position, hg19
  a1, a2     alleles; a1 = the allele the effect (z) refers to
  z          GWAS z-score for a1 (sign = direction of effect)
  pip        SuSiE posterior inclusion probability
  label      positive / negative / unlabelled

"""

import gzip
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "interim")

SCZ_FINEMAP = os.path.join(RAW, "media-4.xlsx")
SCZ_SHEET = "Supplementary Table 4"
SCZ_SUMSTATS = os.path.join(RAW, "PGC3_SCZ_wave3.core.autosome.public.v3.vcf.tsv.gz")
BD_FINEMAP = os.path.join(
    RAW, "Mullins_dentist_2021_only_susie_insampleLD_windows.merged.csv")

# Q2 label thresholds (same for both disorders).
POSITIVE_PIP = 0.5
NEGATIVE_PIP = 0.01

# Extended MHC region on hg19 (chromosome 6, 25-34 Mb).
MHC_CHR, MHC_START, MHC_END = 6, 25_000_000, 34_000_000

# Final column order shared by both tables.
COLUMNS = ["disorder", "locus_id", "cs_id", "rsid", "chr", "pos_hg19",
           "a1", "a2", "z", "pip", "label"]

def shared_filters_before_alleles(df, disorder):
    """Steps d-f: deduplicate, drop non-rs IDs, drop MHC."""
    # d. One row per (locus, credible set, SNP).
    df = df.drop_duplicates(subset=["locus_id", "cs_id", "rsid"])

    # e. Keep only proper rs IDs ("rs" followed by digits).
    df = df[df["rsid"].str.match(r"^rs\d+$")]

    # f. Drop SNPs inside the extended MHC.
    in_mhc = ((df["chr"] == MHC_CHR)
              & df["pos_hg19"].between(MHC_START, MHC_END))
    df = df[~in_mhc]
    return df

def shared_filters_after_alleles(df, disorder):
    """Steps h-i: SNVs only, add Q2 labels, fix column order."""
    # h. SNVs only: both alleles must be exactly one base (A, C, G or T).
    is_snv = (df["a1"].str.fullmatch(r"[ACGT]")
              & df["a2"].str.fullmatch(r"[ACGT]"))
    df = df[is_snv]

    # i. Q2 labels from PIP.
    df = df.copy()
    df["label"] = np.select(
        [df["pip"] >= POSITIVE_PIP, df["pip"] < NEGATIVE_PIP],
        ["positive", "negative"],
        default="unlabelled")

    df["disorder"] = disorder
    return df[COLUMNS].sort_values(["locus_id", "cs_id", "pip"],
                                   ascending=[True, True, False])

def load_scz_finemap():
    """Steps a-c for SCZ."""
    # a. Load. Read locus as text so IDs like "002" keep their zeros.
    raw = pd.read_excel(SCZ_FINEMAP, sheet_name=SCZ_SHEET,
                        dtype={"locus": str, "CS": str, "rsid": str})

    # Rename to the shared schema. Mawson's chromosome/BP are hg19.
    df = pd.DataFrame({
        "locus_id": "SCZ_" + raw["locus"].str.strip(),
        "cs_id": raw["CS"].str.strip(),           # e.g. "L1"
        "rsid": raw["rsid"].astype(str).str.strip(),
        "chr": pd.to_numeric(raw["chromosome"], errors="coerce"),
        "pos_hg19": pd.to_numeric(raw["BP"], errors="coerce"),
        "pip": pd.to_numeric(raw["PIP"], errors="coerce"),
    })

    # b. Junk rows: anything missing an rs ID, position or PIP.
    df = df.dropna(subset=["rsid", "chr", "pos_hg19", "pip"])
    df = df[df["rsid"].str.lower() != "nan"]

    # c. Credible-set members only: Mawson's table already lists only
    #    members, so nothing to remove.

    df["chr"] = df["chr"].astype(int)
    df["pos_hg19"] = df["pos_hg19"].astype(int)
    return df


def read_sumstats_header(path):
    """Find the column header in a PGC .vcf.tsv.gz file."""
    with gzip.open(path, "rt") as fh:
        for i, line in enumerate(fh):
            if line.startswith("##"):
                continue                      # metadata comment
            names = line.lstrip("#").rstrip("\n").split("\t")
            return i + 1, names
    raise ValueError(f"No header line found in {path}")


def load_scz_alleles(wanted_rsids):
    """Step g (part 1): A1/A2 and z for the SCZ SNPs, from the GWAS file.

    The file has millions of rows, so it is read in chunks and only rows
    whose rs ID is in `wanted_rsids` are kept.
    """
    skip, names = read_sumstats_header(SCZ_SUMSTATS)

    # Find the columns we need, allowing for small naming differences.
    def pick(options):
        for o in options:
            if o in names:
                return o
        raise KeyError(f"None of {options} in sumstats columns {names}")

    id_col = pick(["ID", "SNP", "rsid", "RSID"])
    a1_col = pick(["A1"])
    a2_col = pick(["A2"])
    beta_col = pick(["BETA", "LOGOR", "OR"])
    se_col = pick(["SE"])

    keep = []
    for chunk in pd.read_csv(SCZ_SUMSTATS, sep="\t", skiprows=skip,
                             header=None, names=names,
                             usecols=[id_col, a1_col, a2_col, beta_col, se_col],
                             dtype=str, chunksize=1_000_000):
        keep.append(chunk[chunk[id_col].isin(wanted_rsids)])
    ss = pd.concat(keep)

    beta = pd.to_numeric(ss[beta_col], errors="coerce")
    if beta_col == "OR":
        beta = np.log(beta)                    # odds ratio -> log odds
    se = pd.to_numeric(ss[se_col], errors="coerce")

    out = pd.DataFrame({"rsid": ss[id_col].values,
                        "a1": ss[a1_col].str.upper().values,
                        "a2": ss[a2_col].str.upper().values,
                        "z": (beta / se).values})

    # If an rs ID appears more than once (rare), keep the first.
    out = out.drop_duplicates("rsid")
    out.to_csv(os.path.join(OUT, "scz_sumstats_subset.csv"), index=False)
    return out


def build_scz():
    df = load_scz_finemap()
    df = shared_filters_before_alleles(df, "SCZ")

    # g. Attach alleles and z from the GWAS summary statistics.
    alleles = load_scz_alleles(set(df["rsid"]))
    df = df.merge(alleles, on="rsid", how="inner")   # drops unmatched SNPs

    return shared_filters_after_alleles(df, "SCZ")

def build_bd():
    # a. Load everything as text first so junk rows don't break parsing.
    raw = pd.read_csv(BD_FINEMAP, dtype=str)
    df = pd.DataFrame({
        "locus_id": "BD_" + raw["LOCUS"].str.strip(),
        "cs_id": raw["CREDIBLE_SET"].str.strip(),
        "rsid": raw["SNP"].str.strip(),
        "chr": pd.to_numeric(raw["CHR"], errors="coerce"),
        "pos_hg19": pd.to_numeric(raw["BP"], errors="coerce"),
        "a1": raw["A1"].str.strip().str.upper(),
        "a2": raw["A2"].str.strip().str.upper(),
        # In this PolyFun/SuSiE format, Z refers to A1 (the effect allele).
        "z": pd.to_numeric(raw["Z"], errors="coerce"),
        "pip": pd.to_numeric(raw["PIP"], errors="coerce"),
    })

    # b. Junk rows: the file contains a row whose text fields read "TRUE"
    #    (CHR 1, BP 1, PIP 1). Drop it and anything missing key values.
    df = df[df["rsid"].str.upper() != "TRUE"]
    df = df.dropna(subset=["rsid", "chr", "pos_hg19", "pip", "cs_id"])

    # c. Credible-set members only (CREDIBLE_SET 0 = not in a set).
    df = df[pd.to_numeric(df["cs_id"], errors="coerce") > 0]

    df["chr"] = df["chr"].astype(int)
    df["pos_hg19"] = df["pos_hg19"].astype(int)
    df = shared_filters_before_alleles(df, "BD")

    # g. Alleles are already present for BD.

    return shared_filters_after_alleles(df, "BD")

# MAIN

def main():
    os.makedirs(OUT, exist_ok=True)

    scz = build_scz()
    bd = build_bd()

    scz.to_csv(os.path.join(OUT, "candidates_scz.csv"), index=False)
    bd.to_csv(os.path.join(OUT, "candidates_bd.csv"), index=False)
    both = pd.concat([bd, scz], ignore_index=True)
    both.to_csv(os.path.join(OUT, "candidates.csv"), index=False)

if __name__ == "__main__":
    main()