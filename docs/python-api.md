# Python API

## Single structure

`Frustratometer(mode, ...)` is a factory that returns the right model for the chosen mode.
Use `from_pdb` to run on a single file:

```python
from pytorch_frustratometer import Frustratometer, Coefficients

# Default: singleresidue + mutational + configurational
model  = Frustratometer("all")
result = model.from_pdb("my_protein.pdb")

fi_sr   = result["singleresidue"]    # [B, L] per-residue frustration index
fi_mut  = result["mutational"]       # [B, E] per-contact frustration index
fi_conf = result["configurational"]  # [B, E] per-contact frustration index
```

## Smooth frustration (fast pairwise, no decoys)

```python
from pytorch_frustratometer import Frustratometer

model  = Frustratometer("smooth")
result = model.from_pdb("my_protein.pdb")

fi_smooth = result["smooth"]   # [B, E] -(Fi + Fj) per contact edge
```

## Batch processing with DataLoader

```python
from pytorch_frustratometer import (
    Frustratometer, Coefficients,
    FrustratometerDataset, collate_frustratometer,
)
from torch.utils.data import DataLoader

coeff   = Coefficients.from_dict({"mode": "configurational", "tert_frust_ndecoys": 1000})
dataset = FrustratometerDataset(["protein1.pdb", "protein2.pdb"], coeff)
loader  = DataLoader(dataset, batch_size=4, collate_fn=collate_frustratometer)
model   = Frustratometer("configurational", coefficients=coeff)

for batch in loader:
    result = model(batch)
    print(result["configurational"])   # [B, E] frustration index per contact edge
```

`FrustratometerDataset` also accepts a directory of PDB/mmCIF files or a plain-text file
listing one path per line — the same inputs accepted by the CLI `--structure` option.

[Back to the README](../README.md)
