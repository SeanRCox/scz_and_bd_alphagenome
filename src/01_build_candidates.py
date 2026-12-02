"""Build the candidate SNP tables for BD and SCZ."""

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

POSITIVE_PIP = 0.5
NEGATIVE_PIP = 0.01
MHC_CHR, MHC_START, MHC_END = 6, 25_000_000, 34_000_000
COLUMNS = ["disorder", "locus_id", "cs_id", "rsid", "chr", "pos_hg19",
           "a1", "a2", "z", "pip", "label"]

def shared_filters_before_alleles(df, disorder):
    """Deduplicate and remove non-rs IDs and MHC variants."""
    df = df.drop_duplicates(subset=["locus_id", "cs_id", "rsid"])

    df = df[df["rsid"].str.match(r"^rs\d+$")]
    in_mhc = ((df["chr"] == MHC_CHR)
              & df["pos_hg19"].between(MHC_START, MHC_END))
    df = df[~in_mhc]
    return df


def shared_filters_after_alleles(df, disorder):
    """Keep SNVs and add PIP labels."""
    is_snv = (df["a1"].str.fullmatch(r"[ACGT]")
              & df["a2"].str.fullmatch(r"[ACGT]"))
    df = df[is_snv]

    df = df.copy()
    df["label"] = np.select(
        [df["pip"] >= POSITIVE_PIP, df["pip"] < NEGATIVE_PIP],
        ["positive", "negative"],
        default="unlabelled")

    df["disorder"] = disorder
    return df[COLUMNS].sort_values(["locus_id", "cs_id", "pip"],
                                   ascending=[True, True, False])


def load_scz_finemap():
    """Load the SCZ fine-mapping table."""
    raw = pd.read_excel(SCZ_FINEMAP, sheet_name=SCZ_SHEET,
                        dtype={"locus": str, "CS": str, "rsid": str})

    df = pd.DataFrame({
        "locus_id": "SCZ_" + raw["locus"].str.strip(),
        "cs_id": raw["CS"].str.strip(),
        "rsid": raw["rsid"].astype(str).str.strip(),
        "chr": pd.to_numeric(raw["chromosome"], errors="coerce"),
        "pos_hg19": pd.to_numeric(raw["BP"], errors="coerce"),
        "pip": pd.to_numeric(raw["PIP"], errors="coerce"),
    })

    df = df.dropna(subset=["rsid", "chr", "pos_hg19", "pip"])
    df = df[df["rsid"].str.lower() != "nan"]

    df["chr"] = df["chr"].astype(int)
    df["pos_hg19"] = df["pos_hg19"].astype(int)
    return df


def read_sumstats_header(path):
    """Find the header and number of lines to skip in a PGC summary file."""
    with gzip.open(path, "rt") as fh:
        for i, line in enumerate(fh):
            if line.startswith("##"):
                continue                      # metadata comment
            names = line.lstrip("#").rstrip("\n").split("\t")
            return i + 1, names
    raise ValueError(f"No header line found in {path}")


def load_scz_alleles(wanted_rsids):
    """Get SCZ alleles and z-scores from the GWAS summary statistics."""
    skip, names = read_sumstats_header(SCZ_SUMSTATS)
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
        beta = np.log(beta)
    se = pd.to_numeric(ss[se_col], errors="coerce")

    out = pd.DataFrame({"rsid": ss[id_col].values,
                        "a1": ss[a1_col].str.upper().values,
                        "a2": ss[a2_col].str.upper().values,
                        "z": (beta / se).values})

    out = out.drop_duplicates("rsid")
    out.to_csv(os.path.join(OUT, "scz_sumstats_subset.csv"), index=False)
    return out


def build_scz():
    df = load_scz_finemap()
    df = shared_filters_before_alleles(df, "SCZ")
    alleles = load_scz_alleles(set(df["rsid"]))
    df = df.merge(alleles, on="rsid", how="inner")

    return shared_filters_after_alleles(df, "SCZ")


def build_bd():
    raw = pd.read_csv(BD_FINEMAP, dtype=str)
    df = pd.DataFrame({
        "locus_id": "BD_" + raw["LOCUS"].str.strip(),
        "cs_id": raw["CREDIBLE_SET"].str.strip(),
        "rsid": raw["SNP"].str.strip(),
        "chr": pd.to_numeric(raw["CHR"], errors="coerce"),
        "pos_hg19": pd.to_numeric(raw["BP"], errors="coerce"),
        "a1": raw["A1"].str.strip().str.upper(),
        "a2": raw["A2"].str.strip().str.upper(),
        "z": pd.to_numeric(raw["Z"], errors="coerce"),
        "pip": pd.to_numeric(raw["PIP"], errors="coerce"),
    })

    df = df[df["rsid"].str.upper() != "TRUE"]
    df = df.dropna(subset=["rsid", "chr", "pos_hg19", "pip", "cs_id"])

    df = df[pd.to_numeric(df["cs_id"], errors="coerce") > 0]

    df["chr"] = df["chr"].astype(int)
    df["pos_hg19"] = df["pos_hg19"].astype(int)
    df = shared_filters_before_alleles(df, "BD")

    return shared_filters_after_alleles(df, "BD")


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