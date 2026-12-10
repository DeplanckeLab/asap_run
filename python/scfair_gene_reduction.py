"""One row per Ensembl gene ID, for the scFAIR-compliant H5AD export (loom_to_h5ad_chunked.v8.py --scfair_genes).

ASAP keeps every row of the uploaded file, so the loom's var index (Accession) is not unique: several rows can share an
Ensembl ID (R make.unique copies such as Flg, Flg.1; a gene and one of its aliases), and every gene not found in
Ensembl is "__unknown". scFAIR needs a var index of unique Ensembl IDs. This export therefore leaves out the unknown
genes and keeps one row per ID, as the dataset owner chose on the compliance page:
- keep_max (default): the row with the most counts in X (ties: the first row); never mixes two genes' counts;
- keep_first: the first row in the loom;
- sum: the sum of the rows (every count kept, but possibly another gene's counts under that ID).
Output genes keep the loom order of each ID's first row. The plain H5AD export is unchanged (every row, -1/-2 suffixes).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

POLICIES = ("keep_max", "keep_first", "sum")
UNKNOWN_ID = "__unknown"
EXAMPLE_LIMIT = 3


def is_unknown(value: str) -> bool:
    v = str(value).strip()
    return v == "" or v == UNKNOWN_ID


@dataclass
class GeneReduction:
    policy: str
    n_genes_in: int
    keep_rows: np.ndarray            # loom row giving each output gene its var / varm values
    accessions: list[str]            # output var index: unique Ensembl IDs
    gene_map: object                 # scipy CSR, n_genes_in x n_out, 0/1: (cells x genes) @ gene_map -> cells x n_out
    unknown_rows: list[int] = field(default_factory=list)
    repeated: dict[str, list[int]] = field(default_factory=dict)  # ID -> loom rows sharing it

    @property
    def n_genes_out(self) -> int:
        return len(self.accessions)

    def summary(self) -> dict:
        return {
            "policy": self.policy,
            "n_genes_in": int(self.n_genes_in),
            "n_genes_out": int(self.n_genes_out),
            "n_unknown_left_out": len(self.unknown_rows),
            "n_repeated_ids": len(self.repeated),
            "n_rows_sharing_an_id": int(sum(len(r) for r in self.repeated.values())),
        }

    def messages(self, names: list[str] | None = None) -> list[str]:
        """Notes for output.json: what was left out or merged, with a few examples (names = loom gene names)."""
        def label(i: int) -> str:
            return str(names[i]) if names is not None and i < len(names) and str(names[i]).strip() else f"row {i + 1}"

        out: list[str] = []
        if self.unknown_rows:
            ex = ", ".join(label(i) for i in self.unknown_rows[:EXAMPLE_LIMIT])
            more = ", ..." if len(self.unknown_rows) > EXAMPLE_LIMIT else ""
            out.append(f"{len(self.unknown_rows):,} genes not found in Ensembl were left out ({ex}{more}).")
        if self.repeated:
            what = {"keep_max": "the row with the most counts was kept",
                    "keep_first": "the first row was kept",
                    "sum": "the rows were summed"}[self.policy]
            examples = []
            for acc, rows in list(self.repeated.items())[:EXAMPLE_LIMIT]:
                examples.append(f"{acc}: {', '.join(label(i) for i in rows)}")
            more = "; ..." if len(self.repeated) > EXAMPLE_LIMIT else ""
            out.append(f"{len(self.repeated):,} Ensembl IDs were shared by several genes "
                       f"({sum(len(r) for r in self.repeated.values()):,} rows); for each, {what} "
                       f"({'; '.join(examples)}{more}).")
        return out


def plan_gene_reduction(accessions: list[str], policy: str, row_totals: np.ndarray | None = None) -> GeneReduction:
    """Rows to keep (or sum) so that the output has one row per known Ensembl ID.

    row_totals (sum of X per loom row) is needed for keep_max.
    """
    from scipy import sparse

    if policy not in POLICIES:
        raise ValueError(f"Unknown --scfair_genes policy {policy!r}; expected one of {', '.join(POLICIES)}")
    if policy == "keep_max" and row_totals is None:
        raise ValueError("keep_max needs the per-gene totals of X")
    n = len(accessions)
    groups: dict[str, list[int]] = {}
    unknown_rows: list[int] = []
    for i, acc in enumerate(accessions):
        if is_unknown(acc):
            unknown_rows.append(i)
            continue
        groups.setdefault(str(acc).strip(), []).append(i)

    out_ids = list(groups.keys())  # dict order = order of each ID's first row
    keep_rows = np.empty(len(out_ids), dtype=np.int64)
    map_rows: list[int] = []
    map_cols: list[int] = []
    repeated: dict[str, list[int]] = {}
    for j, acc in enumerate(out_ids):
        rows = groups[acc]
        if len(rows) > 1:
            repeated[acc] = rows
        if policy == "keep_max" and len(rows) > 1:
            totals = np.asarray(row_totals)[rows]
            keep = rows[int(np.argmax(totals))]  # argmax returns the first maximum: ties keep the first row
        else:
            keep = rows[0]
        keep_rows[j] = keep
        members = rows if policy == "sum" else [keep]
        map_rows.extend(members)
        map_cols.extend([j] * len(members))

    gene_map = sparse.csr_matrix(
        (np.ones(len(map_rows), dtype=np.float32), (np.asarray(map_rows), np.asarray(map_cols))),
        shape=(n, len(out_ids)),
    )
    return GeneReduction(policy=policy, n_genes_in=n, keep_rows=keep_rows, accessions=out_ids, gene_map=gene_map,
                         unknown_rows=unknown_rows, repeated=repeated)


def row_totals_from_loom(dataset, n_cells: int, chunk_cells: int) -> np.ndarray:
    """Sum of each loom row (gene) over all cells, read in blocks of cells. NaN values count as 0."""
    totals = np.zeros(int(dataset.shape[0]), dtype=np.float64)
    for start in range(0, n_cells, chunk_cells):
        block = np.asarray(dataset[:, start:min(start + chunk_cells, n_cells)], dtype=np.float64)
        totals += np.nansum(block, axis=1)
    return totals
