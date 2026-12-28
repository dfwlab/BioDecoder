# BioDecoder

This repository reproduces the analysis of circulating miRNAs in GSE73002 and three external cohorts. Use the original CPU environment when reproducing published numbers. Recorded versions include Python 3.9.2, PyTorch 2.8.0+cu128, pandas 1.2.4, SciPy 1.6.3 and scikit-learn 0.24.2. The analysis also uses NumPy, imbalanced-learn, Matplotlib, Jupyter/IPython, rpy2 and R with limma. 

## Inputs and execution

Keep Data, Models, Notebooks and Results together. Supply 4,113 original GSE73002 microarray files under `Data/GSE73002_RAW/` with their original filenames ending in `.txt.gz`. Use the same annotation snapshots and processed GEO metadata.

Run each notebook from top to bottom with a fresh kernel, starting in the project root or Notebooks directory. Keep `study.py` beside the notebooks. No network access is required. Figures appear inline. Keep Data and Models between steps. They contain generated TSV matrices, model weights, scalers, masks and supporting tables. Results contains article figures, the reference workbook and generated tables.

| Step | Analysis | Article outputs |
| --- | --- | --- |
| 01 | Normalize all common probes, split by diagnosis and apply SMOTE to Train only | Discovery, Test, Train, Validation, augmented Train and benign matrices |
| 02 | Screen probes in Discovery and fit limma with array layout | Figure 2A–B, differential miRNAs |
| 03 | Map miRDB predictions with scores ≥80 and test human KEGG enrichment | Figure 2C–D, enrichment table and network links |
| 04 | Select RF on validation AUC and neural checkpoints on validation loss | Figure 3B–G, S2–S3, performance and network paths |
| 05-1 | Align external samples and miRNAs | GSE211692 women, GSE197020 and GSE58606 |
| 05-2 | Direct evaluation and transfer with source scaling | Figure 3H–I, S5, S8 and external performance |
| 05-3 | Train KEGG-matched PASNet-57 and P-NET-57 adaptations | Figure S6 |
| 05-4 | Compare transfer with random initialization using matched inputs and training-subset scaling | Figure S7 |
| 06-1 | Score benign samples, rank pathways and export Cytoscape nodes and edges | Figures 4A and 5A–F, pathway weights |
| 06-2 | Compare layer distances and silhouettes in Test | Figures 4B and S4 |
| 99 | Optionally check the rerun against Results/Tables.xlsx and reported AUC labels | Prints discrepancies without changing results |

The model comparisons adapt [PASNet](https://github.com/DataX-JieHao/PASNet) and [P-NET](https://github.com/marakeby/pnet_prostate_paper) to the study inputs and shared KEGG topology.
