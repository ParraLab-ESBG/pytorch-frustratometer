# Package layout

```
pytorch_frustratometer/
├── algorithm/          # Core models: Frustratometer3, ConfigurationalFrustratometer, etc.
├── data/               # FrustratometerDataset, IO parsers, AWSEM gamma coefficients (.dat)
├── features/           # Feature computation: distances, neighbor graphs, geometry
├── structure/          # PDB parsing, residue constants, ideal atom placement
├── utils/              # Loss functions, frustration weights, shared utilities
├── plots/              # Visualization: frustration maps, outlier analysis, comparisons
└── coefficients.py     # Coefficients dataclass (hyperparameters for all modes)
```

[Back to the README](../README.md)
