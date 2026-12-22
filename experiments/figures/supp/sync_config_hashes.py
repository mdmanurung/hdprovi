"""Purpose: write the live data paths and SHA-256 digests of Table S1 back into config.yaml, and list them in cache_inventory.json.
Run:     python experiments/figures/supp/sync_config_hashes.py   (after supp/make_ed_and_tables.py)
Inputs:  output/tables/table_s1_datasets.tsv [make_ed_and_tables.py]
         config.yaml
Outputs: config.yaml                          [path, sha256, ambient_path, ambient_sha256 per dataset updated in place]
         output/tables/cache_inventory.json   [one entry per dataset: live path, exists, digest]
"""

import json
import re
from pathlib import Path

import pandas as pd

FIG = Path(__file__).resolve().parents[1]
s1 = pd.read_csv(FIG / "output/tables/table_s1_datasets.tsv", sep="\t").set_index("dataset")
lines = (FIG / "config.yaml").read_text().splitlines()

# Walk the datasets block; a dataset key sits at two spaces, its fields at four
out, current, seen = [], None, {}
in_datasets = False
for line in lines:
    if re.match(r"^datasets:", line):
        in_datasets = True
    elif re.match(r"^\S", line):
        in_datasets = False
    m = re.match(r"^  (\w+):\s*$", line) if in_datasets else None
    if m:
        current = m.group(1)
        seen[current] = set()
    field = re.match(r"^    (path|sha256|ambient_path|ambient_sha256):", line) if (in_datasets and current in s1.index) else None
    if field:
        new = {
            "path": s1.loc[current, "h5ad_path"],
            "sha256": s1.loc[current, "h5ad_sha256"],
            "ambient_path": s1.loc[current, "ambient_path"],
            "ambient_sha256": s1.loc[current, "ambient_sha256"],
        }[field.group(1)]
        out.append(f'    {field.group(1)}: "{new}"')
        seen[current].add(field.group(1))
        continue
    out.append(line)
(FIG / "config.yaml").write_text("\n".join(out) + "\n")

inventory = {
    ds: {
        "h5ad_path": r["h5ad_path"],
        "h5ad_exists": Path(r["h5ad_path"]).exists(),
        "h5ad_sha256": r["h5ad_sha256"],
        "ambient_path": r["ambient_path"],
        "ambient_exists": Path(r["ambient_path"]).exists(),
        "ambient_sha256": r["ambient_sha256"],
    }
    for ds, r in s1.iterrows()
}
(FIG / "output/tables/cache_inventory.json").write_text(json.dumps(inventory, indent=1))
print({ds: (v["h5ad_exists"], v["ambient_exists"]) for ds, v in inventory.items()})
