"""
STEP 2: MOVE CANDIDATES TO GRCh38 AND ORIENT ALLELES

This maps the Step 1 candidate SNPs to GRCh38 and expresses each GWAS
z-score for the genome REF/ALT orientation.

Processing
  a. Read candidates.csv from Step 1.
  b. Resolve unique rs IDs through MyVariant, with a cached hg38 lookup.
  c. Match GWAS alleles to dbSNP REF/ALT on either strand.
  d. Drop unmatched variants and chromosome mismatches.
  e. Add GRCh38 coordinates, strand flags, z_alt and variant_id.

Outputs
  candidates_hg38.csv    candidates in GRCh38 REF/ALT orientation
  step2_unresolved.csv   dropped SNP rows and the reason

"""

import os
import re
import time

import numpy as np
import pandas as pd
import requests



# Paths are built from the repo root (the folder ABOVE src/).
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTERIM = os.path.join(ROOT, "data", "interim")

IN_FILE = os.path.join(INTERIM, "candidates.csv")
OUT_FILE = os.path.join(INTERIM, "candidates_hg38.csv")
CACHE_FILE = os.path.join(INTERIM, "myvariant_hg38_cache.csv")
UNRESOLVED_FILE = os.path.join(INTERIM, "step2_unresolved.csv")

MYVARIANT_URL = "https://myvariant.info/v1/query"
BATCH_SIZE = 1000      # MyVariant accepts up to 1000 IDs per POST
PAUSE_SECONDS = 1.0    # wait between batches, to be polite to the server

# Base complements, for strand flips.
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}



# HGVS IDs for SNVs look like "chr7:g.2029867G>A".
HGVS_SNV = re.compile(r"^chr(\w+):g\.(\d+)([ACGT])>([ACGT])$")


def query_myvariant(rsids):
    """Ask MyVariant for the GRCh38 HGVS IDs of a list of rs IDs.

    Returns a DataFrame with one row per (rsid, dbSNP allele):
        rsid, chr_hg38, pos_hg38, ref, alt
    rs IDs with no hit come back as a row with missing values, so the
    cache remembers them and they are not re-queried every run.
    """
    rows = []
    for i in range(0, len(rsids), BATCH_SIZE):
        batch = rsids[i:i + BATCH_SIZE]

        # Up to 3 attempts per batch, in case of a temporary network error.
        for attempt in range(3):
            try:
                resp = requests.post(
                    MYVARIANT_URL,
                    data={"q": ",".join(batch),
                          "scopes": "dbsnp.rsid",
                          "fields": "_id",
                          # No "size" here: MyVariant's default returns up
                          # to 10 hits per rs ID, enough for every allele
                          # (a SNP has at most 3 ALTs). Asking for more
                          # trips its "Too Many Hits Requested" limit.
                          "assembly": "hg38"},
                    timeout=120)
                resp.raise_for_status()
                hits = resp.json()
                break
            except requests.exceptions.RequestException:
                time.sleep(5)
        else:
            raise RuntimeError("MyVariant failed 3 times; try again later.")

        found = set()
        for hit in hits:
            rsid = hit.get("query")
            if hit.get("notfound"):
                continue
            m = HGVS_SNV.match(hit.get("_id", ""))
            if m is None:
                continue          # indel or other non-SNV record: ignore
            rows.append({"rsid": rsid,
                         "chr_hg38": m.group(1),
                         "pos_hg38": int(m.group(2)),
                         "ref": m.group(3),
                         "alt": m.group(4)})
            found.add(rsid)

        # Remember "not found" so the cache covers every queried rs ID.
        for rsid in set(batch) - found:
            rows.append({"rsid": rsid, "chr_hg38": None, "pos_hg38": None,
                         "ref": None, "alt": None})
        time.sleep(PAUSE_SECONDS)

    return pd.DataFrame(rows, columns=["rsid", "chr_hg38", "pos_hg38",
                                       "ref", "alt"])


def lookup_hg38(rsids):
    """Return MyVariant hits for all rs IDs, using and updating the cache."""
    if os.path.exists(CACHE_FILE):
        cache = pd.read_csv(CACHE_FILE, dtype={"chr_hg38": str})
    else:
        cache = pd.DataFrame(columns=["rsid", "chr_hg38", "pos_hg38",
                                      "ref", "alt"])

    missing = sorted(set(rsids) - set(cache["rsid"]))
    if missing:
        new = query_myvariant(missing)
        cache = pd.concat([cache, new], ignore_index=True)
        cache.to_csv(CACHE_FILE, index=False)   # save before going on
    return cache[cache["rsid"].isin(rsids)]



def flip(base):
    """Complement of one base (A<->T, C<->G)."""
    return COMPLEMENT.get(base, base)


def orient(snps, hits):
    """For each SNP (one Step 1 row), pick the MyVariant hit that matches.

    `snps` has rsid, chr, a1, a2, z (plus the other Step 1 columns).
    `hits` has rsid, chr_hg38, pos_hg38, ref, alt (one row per allele).
    Returns (oriented rows, dropped rows with a reason).
    """
    # Pair every SNP row with every hit for its rs ID.
    merged = snps.merge(hits, on="rsid", how="left")

    # Reason a SNP might fail, checked in order.
    no_hit = merged["ref"].isna()

    a1, a2 = merged["a1"], merged["a2"]
    ref, alt = merged["ref"], merged["alt"]
    a1c, a2c = a1.map(flip), a2.map(flip)

    same_strand = ((ref == a1) & (alt == a2)) | ((ref == a2) & (alt == a1))
    other_strand = ((ref == a1c) & (alt == a2c)) | ((ref == a2c) & (alt == a1c))

    # Palindromic SNPs (A/T or C/G): a1's complement is a2, so both strands
    # look the same. Treat them as same strand, and flag them.
    palindromic = a1.map(flip) == a2

    merged["strand_flip"] = other_strand & ~same_strand
    merged["palindromic"] = palindromic
    merged["allele_match"] = same_strand | other_strand

    # Chromosome must agree with Step 1 (guards against bad rs ID mappings).
    merged["chr_ok"] = merged["chr_hg38"].astype(str) == merged["chr"].astype(str)

    good = merged[~no_hit & merged["allele_match"] & merged["chr_ok"]].copy()

    # If more than one hit still matches (rare), prefer a same-strand match,
    # then keep the first.
    key = ["disorder", "locus_id", "cs_id", "rsid"]
    good = (good.sort_values("strand_flip", kind="stable")
                .drop_duplicates(subset=key)
                .sort_index())

    # Which GWAS allele is ALT? Compare on the genome's strand.
    a1_genome = np.where(good["strand_flip"], good["a1"].map(flip), good["a1"])
    good["a1_is_alt"] = a1_genome == good["alt"]

    # z for the ALT allele: z is for a1, so flip its sign if a1 is REF.
    good["z_alt"] = np.where(good["a1_is_alt"], good["z"], -good["z"])

    good["pos_hg38"] = good["pos_hg38"].astype(int)
    good["variant_id"] = ("chr" + good["chr"].astype(str) + ":"
                          + good["pos_hg38"].astype(str) + ":"
                          + good["ref"] + ">" + good["alt"])

    # Everything that did not make it, with one reason per SNP row.
    kept = set(map(tuple, good[key].values))
    dropped = snps[[tuple(r) not in kept for r in snps[key].values]].copy()
    found_ids = set(hits.dropna(subset=["ref"])["rsid"])
    any_match = set(merged.loc[merged["allele_match"], "rsid"])
    dropped["reason"] = np.select(
        [~dropped["rsid"].isin(found_ids),
         ~dropped["rsid"].isin(any_match)],
        ["rs ID not found on GRCh38",
         "no dbSNP allele matches GWAS a1/a2"],
        default="chromosome differs from Step 1")
    return good, dropped



def main():
    # a. Load Step 1 output.
    snps = pd.read_csv(IN_FILE, dtype={"cs_id": str, "chr": str})

    # b. Look up every unique rs ID (BD and SCZ together, one cache).
    hits = lookup_hg38(sorted(snps["rsid"].unique()))

    # c-d. Match alleles, drop what can't be placed.
    good, dropped = orient(snps, hits)

    # f. Save. Step 1 columns first, new columns after.
    cols = ["disorder", "locus_id", "cs_id", "rsid", "chr", "pos_hg19",
            "pos_hg38", "ref", "alt", "a1", "a2", "a1_is_alt", "z", "z_alt",
            "strand_flip", "palindromic", "pip", "label", "variant_id"]
    good[cols].to_csv(OUT_FILE, index=False)
    dropped.to_csv(UNRESOLVED_FILE, index=False)


if __name__ == "__main__":
    main()