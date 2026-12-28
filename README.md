# BioDecoder
### BioDecoder: A Biologically Interpretable Circulating miRNAs Decoder for Non-Invasive Breast Cancer Diagnosis
In this study, we developed the miRNA Biological Decoding Path (miBDP) and constructed BioDecoder, a biologically interpretable neural network model for early breast cancer detection. 
<img width="2172" height="898" alt="图片" src="https://github.com/user-attachments/assets/985b0b16-3314-474a-b507-3df47836d09f" />

## Environment
Python 3.9.2, PyTorch 2.8.0+cu128, pandas 1.2.4, SciPy 1.6.3 and scikit-learn 0.24.2; 
The analysis also uses NumPy, imbalanced-learn, Matplotlib, Jupyter/IPython, rpy2 and R with limma. 

## Inputs and execution

Keep Data, Models, Notebooks and Results together. Supply 4,113 original GSE73002 microarray files under `Data/GSE73002_RAW/` with their original filenames ending in `.txt.gz`. Use the same annotation snapshots and processed GEO metadata.

Run each notebook from top to bottom with a fresh kernel, starting in the project root or Notebooks directory. Keep `study.py` beside the notebooks. No network access is required. Figures appear inline. Keep Data and Models between steps. They contain generated TSV matrices, model weights, scalers, masks and supporting tables. Results contains article figures, the reference workbook and generated tables.

| Step | Analysis |
| --- | --- |
| 01 | Normalize all common probes, split by diagnosis and apply SMOTE to Train only |
| 02 | Screen probes in Discovery and fit limma with array layout |
| 03 | Map miRDB predictions with scores ≥80 and test human KEGG enrichment |
| 04 | Select RF on validation AUC and neural checkpoints on validation loss |
| 05-1 | Align external samples and miRNAs |
| 05-2 | Direct evaluation and transfer with source scaling |
| 05-3 | Train KEGG-matched PASNet-57 and P-NET-57 adaptations |
| 05-4 | Compare transfer with random initialization using matched inputs and training-subset scaling |
| 06-1 | Score benign samples, rank pathways and export Cytoscape nodes and edges |
| 06-2 | Compare layer distances and silhouettes in Test |

The model comparisons adapt [PASNet](https://github.com/DataX-JieHao/PASNet) and [P-NET](https://github.com/marakeby/pnet_prostate_paper) to the study inputs and shared KEGG topology.
