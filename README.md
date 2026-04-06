# iPBA-global-proteomics-AD
In-solution Proximity Biotinylation Assay (iPBA): Revealing signatures of early synaptic network disruption in Alzheimer's disease
# iPBA vs Global Proteomics Analysis Pipeline

Analysis code for: **In-solution Proximity Biotinylation Assay (iPBA): Revealing signatures of early synaptic network disruption in Alzheimer's disease**

---

## Overview

This pipeline compares **Proximity-Based Assay (iPBA)** and **Global proteomics** approaches
for CSF biomarker discovery in Alzheimer's disease, including:

- DEP identification and overlap analysis (PBA vs Global)
- NPTX2 interactor expression across disease stages
- Disease stage sensitivity comparison (MCI / AD)
- KEGG & GO enrichment analysis
- SynGO synaptic gene ontology analysis
- STRING protein interaction network
- Biomarker classification (ML-based panel evaluation)

---

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scipy networkx gseapy openpyxl
pip install xgboost catboost scikit-learn statsmodels
```

---

## Input Data

| File | Description | Source |
|------|-------------|--------|
| `Supplementary Table.xlsx` | Perseus statistical output (PBA & Global DEPs) | This repository |
| Perseus output files (`*_stat_PBA.txt`, `*_stat_Global.txt`) | T-test results per comparison | Generated from Perseus (see below) |
| SynGO annotation file | Synaptic gene ontology | Download from [syngoportal.org](https://syngoportal.org) |
| STRING network files | Protein interaction network | Download from [string-db.org](https://string-db.org) |

### Perseus Settings

Perseus version

- Statistical test: Student's T-test
- FDR threshold: q < 0.05
- Comparisons: MCI vs Con, AD vs Con, MCI+AD vs Con (CI)
- Input: label-free quantification intensities

### STRING Network Settings

1. Go to [string-db.org](https://string-db.org)
2. Input your protein list
3. Export: `string_interactions_short.tsv`, `string_protein_annotations.tsv`, `string_network_coordinates.tsv`
4. Export enrichment clusters: `enrichment.NetworkNeighborAL.tsv`

### SynGO Settings

1. Go to [syngoportal.org](https://syngoportal.org)
2. Upload your gene list
3. Export: `syngo_ontologies_with_annotations_matching_user_input.xlsx`

---

## How to Run

Open `iPBA_vs_Global_Proteomics_Analysis.py` and run sections sequentially:

```bash
python iPBA_vs_Global_Proteomics_Analysis.py
```

Or open in Jupyter / VS Code and run cell by cell.

---

## Analysis Steps & Output

| Section | Description | Output |
|---------|-------------|--------|
| 1. Setup | Data loading & Perseus parsing | — |
| 2. Detection Overview | DEP identification (q < 0.05) | Summary stats |
| 3. Figure 2D | PBA vs Global DEP overlap (UpSet plot) | `fig2d_upset.png/pdf` |
| 4. Figure 2E | NPTX2 interactor dot plot | `fig2e_nptx2_dotplot.png/pdf` |
| 5. Figure 2F | Disease stage sensitivity (lollipop chart) | `fig2f_stage_sensitivity.png/pdf` |
| 6. KEGG Enrichment | Pathway enrichment of PBA DEPs | `kegg_enrichment.png/pdf` |
| 7. GO Bubble Plots | BP & MF enrichment visualization | GO bubble plots |
| 8. SynGO Analysis | Synaptic gene ontology & recurrent gene selection | Summary stats |
| 9. STRING Network | Protein interaction network with cluster annotation | `string_network.png/pdf` |
| 10. SynGO Heatmap | Disease stage heatmap for 82 synaptic proteins | Heatmap |
| 11. Clinical Correlation | DEP × cognitive score correlation | Correlation results |
| 12. Biomarker Classification | Repeated stratified K-fold ML evaluation | AUC results |

---

## Contact

Kyungdo Kim, kkim207@jh.edu
Johns Hopkins University School of Medicine
