# %% [markdown]
# # PBA vs Global Proteomics: Comprehensive Analysis
# 
# This notebook contains the full analysis pipeline comparing **Proximity-Based Assay (PBA)** 
# and **Global proteomics** approaches for CSF biomarker discovery in Alzheimer's disease.
#
# ## Table of Contents
# 1. **Setup & Data Loading** — Common utilities and Perseus output parsing
# 2. **Detection Overview** — Basic statistics and DEP identification
# 3. **Figure 2D** — PBA vs Global DEP overlap (UpSet plot)
# 4. **Figure 2E** — NPTX2 interactor dot plot (heatmap style)
# 5. **Figure 2F** — Disease stage sensitivity comparison
# 6. **Enrichment Analysis** — KEGG & GO enrichment of PBA DEPs
# 7. **GO Bubble Plots** — BP/MF enrichment visualization
# 8. **SynGO Analysis** — Synaptic gene ontology and recurrent gene selection
# 9. **STRING Network** — Protein interaction network with cluster annotation
# 10. **SynGO Heatmap** — Disease stage heatmap for synaptic proteins
# 11. **Clinical Correlation** — DEP × cognitive score correlation
# 12. **Biomarker Classification** — ML-based biomarker panel evaluation

# %% [markdown]
# ---
# ## 1. Setup & Data Loading

# %%
# =============================================================================
# 1. Setup & Data Loading
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Plot defaults
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.linewidth': 0.8,
    'figure.facecolor': 'white',
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

# Color palette
C_PBA = '#C0392B'
C_GLOB = '#2980B9'
C_SHARED = '#8E44AD'

COLORS = {
    'syngo': '#E74C3C',
    'mci_first': '#2ECC71',
    'nptx2_family': '#F39C12',
    'nonsig': '#BDC3C7',
    'sig': '#85C1E9',
}

COLORS_GROUP = {'Con': '#27AE60', 'MCI': '#F39C12', 'AD': '#E74C3C'}


def load_perseus(filename, comparison_label):
    """Load Perseus output file, skipping metadata rows.
    
    Parameters
    ----------
    filename : str
        Path to tab-separated Perseus output file.
    comparison_label : str
        Label used in column headers (e.g., 'CI_Con', 'AD_Con', 'MCI_Con').
    
    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with standardized column names.
    """
    df = pd.read_csv(filename, sep='\t', skiprows=[1, 2])
    cols = {
        f"Student's T-test Significant {comparison_label}": 'Significant',
        f"-Log Student's T-test p-value {comparison_label}": 'negLog10_pvalue',
        f"Student's T-test q-value {comparison_label}": 'q_value',
        f"Student's T-test Difference {comparison_label}": 'log2FC',
        f"Student's T-test Test statistic {comparison_label}": 't_statistic',
        'Genes': 'Gene',
        'First.Protein.Description': 'Description',
    }
    available = {k: v for k, v in cols.items() if k in df.columns}
    df_out = df[list(available.keys())].rename(columns=available)

    for c in ['negLog10_pvalue', 'q_value', 'log2FC', 't_statistic']:
        if c in df_out.columns:
            df_out[c] = pd.to_numeric(df_out[c], errors='coerce')

    df_out['is_significant'] = df_out['Significant'].apply(
        lambda x: str(x).strip() == '+'
    )
    df_out['Gene'] = df_out['Gene'].astype(str).str.strip()
    return df_out


def get_stats(df, gene):
    """Extract fold-change, q-value, and significance for a single gene."""
    row = df[df['Gene'] == gene]
    if len(row) == 0:
        return {
            'detected': False, 'FC': np.nan, 'q': np.nan,
            'sig': False, 'logp': np.nan,
        }
    r = row.iloc[0]
    return {
        'detected': True,
        'FC': r.get('log2FC', np.nan),
        'q': r.get('q_value', np.nan),
        'sig': r.get('is_significant', False),
        'logp': r.get('negLog10_pvalue', np.nan),
    }


def clean_gene_list(gene_list):
    """Split semicolon-delimited gene names and deduplicate."""
    cleaned = []
    for g in gene_list:
        if ';' in str(g):
            cleaned.extend([x.strip() for x in str(g).split(';')])
        else:
            cleaned.append(str(g).strip())
    return list(set(cleaned))


# %%
# Load all 6 datasets (PBA and Global × 3 comparisons)
pba_ci  = load_perseus('CI_con_stat_PBA.txt',    'CI_Con')
pba_ad  = load_perseus('AD_con_stat_PBA.txt',    'AD_Con')
pba_mci = load_perseus('MCI_con_stat_PBA.txt',   'MCI_Con')
glob_ci  = load_perseus('CI_con_stat_Global.txt', 'CI_Con')
glob_ad  = load_perseus('AD_con_stat_Global.txt', 'AD_Con')
glob_mci = load_perseus('MCI_con_stat_Global.txt','MCI_Con')

ALL_DFS = {
    'MCI vs Con':    (pba_mci, glob_mci),
    'AD vs Con':     (pba_ad,  glob_ad),
    'MCI+AD vs Con': (pba_ci,  glob_ci),
}

print(f"Data loaded — PBA: {len(pba_ci)} proteins | Global: {len(glob_ci)} proteins")

# %% [markdown]
# ---
# ## 2. Detection Overview

# %%
# =============================================================================
# 2. Detection Overview
# =============================================================================

pba_genes  = set(pba_ci['Gene'].dropna()) - {'nan'}
glob_genes = set(glob_ci['Gene'].dropna()) - {'nan'}
common_detected = pba_genes & glob_genes

print(f"PBA unique genes:    {len(pba_genes)}")
print(f"Global unique genes: {len(glob_genes)}")
print(f"Common detected:     {len(common_detected)}")

# DEP sets (q < 0.05)
pba_ci_sig  = set(pba_ci[pba_ci['is_significant']]['Gene']) - {'nan'}
glob_ci_sig = set(glob_ci[glob_ci['is_significant']]['Gene']) - {'nan'}
pba_only    = pba_ci_sig - glob_ci_sig
shared      = pba_ci_sig & glob_ci_sig
glob_only   = glob_ci_sig - pba_ci_sig

print(f"\nDEP Overlap (MCI+AD vs Con):")
print(f"  PBA-only: {len(pba_only)} | Shared: {len(shared)} | Global-only: {len(glob_only)}")

# All stage-specific DEP sets
pba_mci_sig  = set(pba_mci[pba_mci['is_significant']]['Gene']) - {'nan'}
pba_ad_sig   = set(pba_ad[pba_ad['is_significant']]['Gene']) - {'nan'}
glob_mci_sig = set(glob_mci[glob_mci['is_significant']]['Gene']) - {'nan'}
glob_ad_sig  = set(glob_ad[glob_ad['is_significant']]['Gene']) - {'nan'}
glob_ci_sig  = set(glob_ci[glob_ci['is_significant']]['Gene']) - {'nan'}

# %% [markdown]
# ---
# ## 3. Figure 2D — UpSet Plot (PBA vs Global DEP Overlap)

# %%
# =============================================================================
# 3. Figure 2D — Publication-ready UpSet Plot
# =============================================================================

fig = plt.figure(figsize=(12, 9))
gs = gridspec.GridSpec(
    3, 3, height_ratios=[0.5, 2.5, 1], width_ratios=[1.2, 0.3, 3],
    hspace=0.08, wspace=0.08,
)

# Intersection data (sorted by size)
intersections = [
    ('PBA-only',    len(pba_only),  [1, 0], C_PBA),
    ('Global-only', len(glob_only), [0, 1], C_GLOB),
    ('Both',        len(shared),    [1, 1], C_SHARED),
]
intersections.sort(key=lambda x: x[1], reverse=True)

# --- Intersection bar chart ---
ax_bars = fig.add_subplot(gs[1, 2])
x_pos = range(len(intersections))
bar_heights = [x[1] for x in intersections]
bar_colors = [x[3] for x in intersections]

bars = ax_bars.bar(
    x_pos, bar_heights, color=bar_colors,
    edgecolor='white', linewidth=2.5, width=0.7,
)
for i, (bar, height) in enumerate(zip(bars, bar_heights)):
    ax_bars.text(
        bar.get_x() + bar.get_width() / 2, height + 8,
        f'{height}', ha='center', va='bottom',
        fontsize=16, fontweight='bold', color='#2C3E50',
    )
    pct = height / sum(bar_heights) * 100
    ax_bars.text(
        bar.get_x() + bar.get_width() / 2, height * 0.5,
        f'{pct:.0f}%', ha='center', va='center',
        fontsize=13, fontweight='bold', color='white',
    )

ax_bars.set_ylabel('Intersection Size', fontsize=13, fontweight='bold', labelpad=10)
ax_bars.set_xlim(-0.6, len(intersections) - 0.4)
ax_bars.set_ylim(0, max(bar_heights) * 1.15)
ax_bars.set_xticks([])
ax_bars.spines['top'].set_visible(False)
ax_bars.spines['right'].set_visible(False)
ax_bars.spines['bottom'].set_visible(False)
ax_bars.yaxis.grid(True, alpha=0.3, linestyle='--')
ax_bars.set_axisbelow(True)

# --- Matrix plot ---
ax_matrix = fig.add_subplot(gs[2, 2])
set_names = ['PBA', 'Global']
n_sets = len(set_names)

ax_matrix.set_xlim(-0.6, len(intersections) - 0.4)
ax_matrix.set_ylim(-0.5, n_sets - 0.5)

for j in range(n_sets):
    ax_matrix.axhline(y=j, color='#F0F0F0', linewidth=1, zorder=0)

for i, (name, count, membership, color) in enumerate(intersections):
    active_y = []
    for j, is_member in enumerate(membership):
        y = n_sets - 1 - j
        if is_member:
            circle = plt.Circle((i, y), 0.22, color=color, zorder=3)
            ax_matrix.add_patch(circle)
            active_y.append(y)
        else:
            circle = plt.Circle((i, y), 0.22, color='#E0E0E0', zorder=2)
            ax_matrix.add_patch(circle)
    if len(active_y) > 1:
        ax_matrix.plot(
            [i, i], [min(active_y), max(active_y)],
            color=color, linewidth=3, zorder=1,
        )

ax_matrix.set_yticks(range(n_sets))
ax_matrix.set_yticklabels(reversed(set_names), fontsize=12, fontweight='bold')
ax_matrix.set_xticks([])
ax_matrix.axis('off')

# --- Set size bars (left) ---
ax_setsize = fig.add_subplot(gs[1, 0])
set_sizes = [len(pba_ci_sig), len(glob_ci_sig)]
set_colors = [C_PBA, C_GLOB]
y_positions = [1, 0]

ax_setsize.barh(y_positions, set_sizes, color=set_colors, edgecolor='white', linewidth=2, height=0.5)
for y, size in zip(y_positions, set_sizes):
    ax_setsize.text(size + 5, y, f'{size}', va='center', fontsize=12, fontweight='bold')

ax_setsize.set_yticks(y_positions)
ax_setsize.set_yticklabels(['PBA DEPs', 'Global DEPs'], fontsize=11, fontweight='bold')
ax_setsize.set_xlabel('Set Size', fontsize=11)
ax_setsize.spines['top'].set_visible(False)
ax_setsize.spines['right'].set_visible(False)
ax_setsize.invert_xaxis()

plt.suptitle(
    'Figure 2D: PBA vs Global DEP Overlap (MCI+AD vs Con, q < 0.05)',
    fontsize=14, fontweight='bold', y=0.98,
)
plt.tight_layout()
plt.savefig('fig2d_upset.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('fig2d_upset.pdf', bbox_inches='tight', facecolor='white')
plt.show()
print("Saved: fig2d_upset.png/pdf")

# %% [markdown]
# ---
# ## 4. Figure 2E — NPTX2 Interactors Dot Plot

# %%
# =============================================================================
# 4. Figure 2E — NPTX2 Interactors Dot Plot (Heatmap Style)
# =============================================================================

genes_e = ['NPTX2', 'NPTX1', 'NPTXR', 'GRIA4', 'C1QB', 'C1QC']
comps_e = ['MCI vs Con', 'AD vs Con', 'MCI+AD vs Con']

# Diverging colormap
cmap_e = LinearSegmentedColormap.from_list(
    'bwr_custom',
    ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#F7F7F7',
     '#FDDBC7', '#F4A582', '#D6604D', '#B2182B'],
)

# Determine FC range for normalization
all_fcs = []
for gene in genes_e:
    for comp in comps_e:
        pba_df, glob_df = ALL_DFS[comp]
        for df in [pba_df, glob_df]:
            s = get_stats(df, gene)
            if s['detected'] and s['sig']:
                all_fcs.append(s['FC'])

fc_max = max(abs(min(all_fcs)), abs(max(all_fcs))) if all_fcs else 1.5
norm_e = Normalize(vmin=-fc_max, vmax=fc_max)


def _q_to_size(q):
    """Map q-value to dot size."""
    if q < 0.001:
        return 500
    elif q < 0.01:
        return 300
    elif q < 0.05:
        return 150
    return 0


fig_e, ax_e = plt.subplots(figsize=(11, 6))

# X positions with gaps
gap = 1.0
x_pos_e = {}
for ci_idx in range(3):
    x_pos_e[(ci_idx, 0)] = ci_idx * (2 + gap) + 0.6   # PBA
    x_pos_e[(ci_idx, 1)] = ci_idx * (2 + gap) + 1.6   # Global

for gi, gene in enumerate(genes_e):
    for ci_idx, comp in enumerate(comps_e):
        pba_df, glob_df = ALL_DFS[comp]
        for ai, (approach, df) in enumerate([('PBA', pba_df), ('Global', glob_df)]):
            s = get_stats(df, gene)
            x = x_pos_e[(ci_idx, ai)]
            y = len(genes_e) - 1 - gi

            if s['detected'] and s['sig']:
                size = _q_to_size(s['q'])
                color = cmap_e(norm_e(s['FC']))
                ax_e.scatter(
                    x, y, s=size, c=[color],
                    edgecolors='black', linewidths=1.5, zorder=3,
                )
                ax_e.text(
                    x, y - 0.38, f"{s['FC']:+.2f}", ha='center', va='top',
                    fontsize=7, color='#333333', fontweight='bold',
                )
            elif s['detected'] and not s['sig']:
                ax_e.scatter(
                    x, y, s=30, c='white',
                    edgecolors='#CCCCCC', linewidths=1, zorder=2, marker='o',
                )

# Grid and separators
for yi in range(len(genes_e)):
    ax_e.axhline(y=yi, color='#F5F5F5', linewidth=1, zorder=0)
for ci_idx in range(1, 3):
    sep_x = ci_idx * (2 + gap) - gap / 2
    ax_e.axvline(x=sep_x, color='#E0E0E0', linewidth=1.2, zorder=0)

# Background shading
for ci_idx in range(3):
    ax_e.axvspan(
        x_pos_e[(ci_idx, 0)] - 0.45, x_pos_e[(ci_idx, 0)] + 0.45,
        alpha=0.05, color=C_PBA, zorder=0,
    )
    ax_e.axvspan(
        x_pos_e[(ci_idx, 1)] - 0.45, x_pos_e[(ci_idx, 1)] + 0.45,
        alpha=0.05, color=C_GLOB, zorder=0,
    )

# Labels
ax_e.set_yticks(range(len(genes_e)))
ax_e.set_yticklabels(reversed(genes_e), fontsize=12, fontweight='bold')

for ci_idx, comp in enumerate(comps_e):
    mid = (x_pos_e[(ci_idx, 0)] + x_pos_e[(ci_idx, 1)]) / 2
    ax_e.text(
        mid, len(genes_e) + 0.3, comp, ha='center', va='bottom',
        fontsize=11, fontweight='bold', color='#2C3E50',
    )
    ax_e.text(
        x_pos_e[(ci_idx, 0)], -0.85, 'PBA', ha='center', fontsize=10,
        fontweight='bold', color=C_PBA,
    )
    ax_e.text(
        x_pos_e[(ci_idx, 1)], -0.85, 'Global', ha='center', fontsize=10,
        fontweight='bold', color=C_GLOB,
    )

# Colorbar
sm = ScalarMappable(cmap=cmap_e, norm=norm_e)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax_e, shrink=0.6, aspect=15, pad=0.02)
cbar.set_label('log2 Fold Change', fontsize=10)

# Size legend
for q_label, q_size in [('q < 0.001', 500), ('q < 0.01', 300), ('q < 0.05', 150)]:
    ax_e.scatter([], [], s=q_size, c='gray', edgecolors='black', linewidths=1, label=q_label)
ax_e.legend(
    loc='upper right', title='Significance', fontsize=8,
    title_fontsize=9, frameon=True, bbox_to_anchor=(1.0, 1.0),
)

x_max = x_pos_e[(2, 1)] + 0.8
ax_e.set_xlim(-0.2, x_max)
ax_e.set_ylim(-1.2, len(genes_e) + 0.8)
ax_e.spines['top'].set_visible(False)
ax_e.spines['right'].set_visible(False)
ax_e.spines['bottom'].set_visible(False)
ax_e.set_xticks([])
ax_e.set_title(
    'Figure 2E: NPTX2 Interactor Expression across Disease Stages',
    fontsize=13, fontweight='bold', pad=20,
)

plt.tight_layout()
plt.savefig('fig2e_nptx2_dotplot.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('fig2e_nptx2_dotplot.pdf', bbox_inches='tight', facecolor='white')
plt.show()
print("Saved: fig2e_nptx2_dotplot.png/pdf")

# %% [markdown]
# ---
# ## 5. Figure 2F — Disease Stage Sensitivity

# %%
# =============================================================================
# 5. Figure 2F — Disease Stage Sensitivity (Lollipop Chart)
# =============================================================================

fig_f, ax_f = plt.subplots(figsize=(10, 6))

comp_labels = ['MCI vs Con', 'AD vs Con', 'MCI+AD vs Con']
pba_counts = [
    pba_mci['is_significant'].sum(),
    pba_ad['is_significant'].sum(),
    pba_ci['is_significant'].sum(),
]
glob_counts = [
    glob_mci['is_significant'].sum(),
    glob_ad['is_significant'].sum(),
    glob_ci['is_significant'].sum(),
]

y_positions = np.array([2, 1, 0])

for i, (y, pba, glob) in enumerate(zip(y_positions, pba_counts, glob_counts)):
    ax_f.plot([glob, pba], [y, y], color='#BDC3C7', linewidth=2, zorder=1)

    # Global dot
    ax_f.scatter(glob, y, s=400, c=C_GLOB, edgecolors='white', linewidths=2, zorder=3)
    ax_f.text(glob, y, f'{glob}', ha='center', va='center', fontsize=10,
              fontweight='bold', color='white')

    # PBA dot (larger for MCI)
    pba_size = 700 if i == 0 else 500
    ax_f.scatter(pba, y, s=pba_size, c=C_PBA, edgecolors='white', linewidths=3, zorder=3)
    ax_f.text(pba, y, f'{pba}', ha='center', va='center',
              fontsize=12 if i == 0 else 10, fontweight='bold', color='white')

    # Ratio badge
    ratio = pba / max(glob, 1)
    badge_x = pba + (pba - glob) * 0.15 + 30

    if i == 0:  # MCI emphasis
        bbox_props = dict(
            boxstyle='round,pad=0.4', facecolor='#FADBD8',
            edgecolor=C_PBA, linewidth=3,
        )
        ax_f.text(
            badge_x, y, f'{ratio:.1f}\u00d7', fontsize=18, fontweight='bold',
            color=C_PBA, ha='left', va='center', bbox=bbox_props,
        )
        ax_f.annotate(
            '\u2605 Early detection', xy=(badge_x + 80, y),
            fontsize=11, color=C_PBA, fontweight='bold', va='center',
        )
    else:
        bbox_props = dict(
            boxstyle='round,pad=0.3', facecolor='#FEF9E7',
            edgecolor='#F39C12', linewidth=1.5,
        )
        ax_f.text(
            badge_x, y, f'{ratio:.1f}\u00d7', fontsize=14, fontweight='bold',
            color='#D35400', ha='left', va='center', bbox=bbox_props,
        )

ax_f.set_yticks(y_positions)
ax_f.set_yticklabels(comp_labels, fontsize=12, fontweight='bold')
ax_f.set_xlabel('Number of DEPs (q < 0.05)', fontsize=12, fontweight='bold')
ax_f.set_xlim(-20, max(pba_counts) * 1.5)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=C_PBA,
           markersize=15, markeredgecolor='white', markeredgewidth=2, label='PBA'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=C_GLOB,
           markersize=12, markeredgecolor='white', markeredgewidth=2, label='Global'),
]
ax_f.legend(handles=legend_elements, loc='lower right', fontsize=11, frameon=True)

ax_f.spines['top'].set_visible(False)
ax_f.spines['right'].set_visible(False)
ax_f.yaxis.grid(True, alpha=0.2)
ax_f.set_axisbelow(True)
ax_f.set_title(
    'Figure 2F: PBA Detects More DEPs at Every Disease Stage',
    fontsize=13, fontweight='bold',
)

plt.tight_layout()
plt.savefig('fig2f_stage_sensitivity.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('fig2f_stage_sensitivity.pdf', bbox_inches='tight', facecolor='white')
plt.show()
print("Saved: fig2f_stage_sensitivity.png/pdf")

# %% [markdown]
# ---
# ## 6. Enrichment Analysis (KEGG)
# 
# > **Note:** Requires `gseapy` and `openpyxl`. Install with:
# > ```
# > pip install gseapy openpyxl
# > ```

# %%
# =============================================================================
# 6. KEGG Enrichment Analysis
# =============================================================================

import gseapy as gp

# Load from supplementary table
EXCEL_PATH = "Supplementary Table.xlsx"
df_s4 = pd.read_excel(EXCEL_PATH, sheet_name='Table S4', header=1)

# Column names
SIG_COL  = "Student's T-test Significant CI_Con"
DIFF_COL = "Student's T-test Difference CI_Con"
QVAL_COL = "Student's T-test q-value CI_Con"
GENE_COL = "Genes"

# Extract DEPs
pba_deps = df_s4[df_s4[SIG_COL] == '+'].copy()
pba_deps['Direction'] = pba_deps[DIFF_COL].apply(lambda x: 'Up' if x > 0 else 'Down')

pba_dep_genes_raw = pba_deps[GENE_COL].dropna().astype(str).str.strip().unique().tolist()
pba_background_raw = df_s4[GENE_COL].dropna().astype(str).str.strip().unique().tolist()

# Clean semicolons
pba_dep_genes = clean_gene_list(pba_dep_genes_raw)
pba_up_genes  = clean_gene_list(
    pba_deps[pba_deps['Direction'] == 'Up'][GENE_COL].dropna().astype(str).str.strip().unique().tolist()
)
pba_down_genes = clean_gene_list(
    pba_deps[pba_deps['Direction'] == 'Down'][GENE_COL].dropna().astype(str).str.strip().unique().tolist()
)
pba_background = clean_gene_list(pba_background_raw)

print(f"PBA DEPs: {len(pba_dep_genes)} (Up: {len(pba_up_genes)}, Down: {len(pba_down_genes)})")
print(f"Background: {len(pba_background)}")


def process_enrichment_result(enrich_obj, n_query_genes, padj_cutoff=0.05):
    """Standardize gseapy enrichment results."""
    df = enrich_obj.results.copy()
    padj_col = next(
        (c for c in ['Adjusted P-value', 'FDR q-val', 'Adjusted_P-value'] if c in df.columns),
        None,
    )
    genes_col = next(
        (c for c in ['Genes', 'Lead_genes', 'genes'] if c in df.columns),
        None,
    )
    if padj_col is None:
        print(f"WARNING: adjusted p-value column not found. Available: {df.columns.tolist()}")
        return df

    df = df[df[padj_col] < padj_cutoff].sort_values(padj_col).copy()
    if genes_col:
        df['GeneCount'] = df[genes_col].apply(lambda x: len(str(x).split(';')))
        df['GeneRatio'] = df['GeneCount'] / n_query_genes
        df['GeneList'] = df[genes_col]
    df = df.rename(columns={padj_col: 'padj'})
    df['-log10(padj)'] = -np.log10(df['padj'].clip(lower=1e-30))
    return df


# Run KEGG enrichment
kegg_all = gp.enrich(
    gene_list=pba_dep_genes,
    gene_sets='KEGG_2021_Human',
    background=pba_background,
    outdir=None,
    no_plot=True,
    cutoff=1.0,
)
kegg_df = process_enrichment_result(kegg_all, len(pba_dep_genes), padj_cutoff=0.05)
print(f"\nKEGG significant terms (padj < 0.05): {len(kegg_df)}")
if len(kegg_df) > 0:
    print(kegg_df[['Term', 'padj', 'GeneCount']].head(20).to_string())


def plot_enrichment_dot(df, title, n_query, top_n=15, figsize=(9, 7)):
    """Create enrichment dot plot."""
    if len(df) == 0:
        print(f"No data to plot for: {title}")
        return None
    plot_df = df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=figsize)
    scatter = ax.scatter(
        plot_df['GeneRatio'], range(len(plot_df)),
        s=plot_df['GeneCount'] * 20,
        c=plot_df['-log10(padj)'],
        cmap='Reds', edgecolors='black', linewidths=0.5, zorder=3,
    )
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df['Term'], fontsize=9)
    ax.set_xlabel('Gene Ratio', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.colorbar(scatter, label='-log10(adj. P-value)', shrink=0.7)
    ax.invert_yaxis()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


if len(kegg_df) > 0:
    fig_kegg = plot_enrichment_dot(kegg_df, 'KEGG Pathway Enrichment — PBA DEPs', len(pba_dep_genes))
    if fig_kegg:
        fig_kegg.savefig('kegg_enrichment.png', dpi=300, bbox_inches='tight')
        fig_kegg.savefig('kegg_enrichment.pdf', bbox_inches='tight')
        plt.show()
        print("Saved: kegg_enrichment.png/pdf")

# %% [markdown]
# ---
# ## 7. GO Enrichment Bubble Plots

# %%
# =============================================================================
# 7. GO Enrichment Bubble Plots (BP & MF)
# =============================================================================

PVALUE_CUTOFF = 0.05
GO_TYPES = ['GO_Biological_Process_2025', 'GO_Molecular_Function_2025']
COMPARISONS = ['MCI', 'AD', 'CI']
METHODS = ['PBA', 'Global']
SUBSET_METHODS = ['PBA_only', 'Global_only']

data_dict = {}

# Load comparison-level GO results
for go_type in GO_TYPES:
    go_short = 'BP' if 'Biological' in go_type else 'MF'
    for comp in COMPARISONS:
        for method in METHODS:
            filename = f"{go_type}_table_DEPs_{comp}_con_{method}.txt"
            key = f"{go_short}_{comp}_{method}"
            try:
                df = pd.read_csv(filename, sep='\t')
                if 'Adjusted P-value' in df.columns:
                    df['Adj_Pvalue'] = pd.to_numeric(df['Adjusted P-value'], errors='coerce')
                if 'Overlap' in df.columns:
                    df['Count'] = df['Overlap'].apply(
                        lambda x: int(str(x).split('/')[0]) if pd.notna(x) else 0
                    )
                if 'Term' in df.columns:
                    df['Term'] = df['Term'].astype(str).str.strip()
                data_dict[key] = df
                print(f"Loaded: {key} ({len(df)} terms)")
            except FileNotFoundError:
                print(f"Not found: {filename}")
                data_dict[key] = pd.DataFrame()

    # Subset-level files
    for subset in SUBSET_METHODS:
        filename = f"{go_type}_table_DEPs_{subset}.txt"
        key = f"{go_short}_{subset}"
        try:
            df = pd.read_csv(filename, sep='\t')
            if 'Adjusted P-value' in df.columns:
                df['Adj_Pvalue'] = pd.to_numeric(df['Adjusted P-value'], errors='coerce')
            if 'Overlap' in df.columns:
                df['Count'] = df['Overlap'].apply(
                    lambda x: int(str(x).split('/')[0]) if pd.notna(x) else 0
                )
            if 'Term' in df.columns:
                df['Term'] = df['Term'].astype(str).str.strip()
            data_dict[key] = df
            print(f"Loaded: {key} ({len(df)} terms)")
        except FileNotFoundError:
            print(f"Not found: {filename}")
            data_dict[key] = pd.DataFrame()


def get_significant_terms(df, pvalue_cutoff=0.05):
    if len(df) == 0:
        return set()
    return set(df[df['Adj_Pvalue'] < pvalue_cutoff]['Term'].dropna().unique())


def create_bubble_data(data_dict, sig_terms, go_type='BP'):
    keys = [k for k in data_dict.keys() if k.startswith(go_type)]
    all_sig = set()
    for key in keys:
        all_sig.update(sig_terms.get(key, set()))

    rows = []
    for term in all_sig:
        row = {'Term': term}
        for key in keys:
            df = data_dict[key]
            if len(df) == 0:
                row[f'{key}_Pvalue'] = np.nan
                row[f'{key}_Count'] = 0
                continue
            term_data = df[df['Term'] == term]
            if len(term_data) > 0:
                row[f'{key}_Pvalue'] = term_data['Adj_Pvalue'].values[0]
                row[f'{key}_Count'] = term_data['Count'].values[0]
            else:
                row[f'{key}_Pvalue'] = np.nan
                row[f'{key}_Count'] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def classify_terms(bubble_data, pvalue_cutoff=0.05):
    pvalue_cols = [c for c in bubble_data.columns if '_Pvalue' in c]
    pba_cols = [c for c in pvalue_cols if ('PBA' in c) and ('Global' not in c)]
    global_cols = [c for c in pvalue_cols if 'Global' in c]

    def _classify(row):
        pba_sig = any(
            row[col] < pvalue_cutoff for col in pba_cols if pd.notna(row[col])
        )
        glob_sig = any(
            row[col] < pvalue_cutoff for col in global_cols if pd.notna(row[col])
        )
        if pba_sig and glob_sig:
            return 'Shared'
        elif pba_sig:
            return 'PBA-specific'
        elif glob_sig:
            return 'Global-specific'
        return 'None'

    bubble_data['Category'] = bubble_data.apply(_classify, axis=1)
    return bubble_data


# Build data
sig_terms_dict = {key: get_significant_terms(df, PVALUE_CUTOFF)
                  for key, df in data_dict.items()}

for go_short in ['BP', 'MF']:
    bubble_data = create_bubble_data(data_dict, sig_terms_dict, go_short)
    bubble_data = classify_terms(bubble_data, PVALUE_CUTOFF)

    # Add min p-value for sorting
    pval_cols = [c for c in bubble_data.columns if '_Pvalue' in c]
    bubble_data['Min_Pvalue'] = bubble_data[pval_cols].min(axis=1)

    print(f"\n{go_short} categories:")
    print(bubble_data['Category'].value_counts())

# %% [markdown]
# ---
# ## 8. SynGO Analysis — Recurrent Gene Selection

# %%
# =============================================================================
# 8. SynGO Analysis — Recurrent Gene Selection
# =============================================================================

syngo_df = pd.read_excel('syngo_ontologies_with_annotations_matching_user_input.xlsx')
print(f"SynGO file: {syngo_df.shape[0]} rows, {syngo_df.shape[1]} columns")

FDR_CUTOFF = 0.05
fdr_col = 'GSEA FDR corrected p-value'
genes_col = 'genes - hgnc_symbol'
term_col = 'GO term name'

sig_syngo = syngo_df[syngo_df[fdr_col] < FDR_CUTOFF].copy()
print(f"Significant terms (FDR < {FDR_CUTOFF}): {len(sig_syngo)}")

# Count gene appearances across significant terms
gene_term_count = Counter()
gene_to_terms = {}

for _, row in sig_syngo.iterrows():
    genes_str = row[genes_col]
    term_name = row[term_col]
    if pd.isna(genes_str):
        continue
    for gene in [g.strip() for g in str(genes_str).split(';')]:
        if gene:
            gene_term_count[gene] += 1
            gene_to_terms.setdefault(gene, []).append(term_name)

sorted_genes = sorted(gene_term_count.items(), key=lambda x: x[1], reverse=True)

MIN_TERM_COUNT = 2
repeated_genes = {g: c for g, c in gene_term_count.items() if c >= MIN_TERM_COUNT}
print(f"\nGenes appearing in >= {MIN_TERM_COUNT} terms: {len(repeated_genes)}")

# Heatmap gene selection (>= 5 terms)
MIN_COUNT_HEATMAP = 5
heatmap_genes = [g for g, c in sorted_genes if c >= MIN_COUNT_HEATMAP]
print(f"Heatmap candidates (>= {MIN_COUNT_HEATMAP} terms): {len(heatmap_genes)}")

print(f"\n{'Gene':<12} {'Count':>6}")
print("-" * 20)
for gene, count in sorted_genes:
    if count >= MIN_COUNT_HEATMAP:
        marker = " *" if gene in ['NPTX1', 'NPTX2', 'NPTXR', 'GRIA4'] else ""
        print(f"{gene:<12} {count:>6}{marker}")

# %% [markdown]
# ---
# ## 9. STRING Network Analysis

# %%
# =============================================================================
# 9. STRING Network Analysis
# =============================================================================

import networkx as nx

# Load STRING data
edges = pd.read_csv('string_interactions_short.tsv', sep='\t')
nodes = pd.read_csv('string_protein_annotations.tsv', sep='\t')
coords = pd.read_csv('string_network_coordinates.tsv', sep='\t')
clusters = pd.read_csv('enrichment.NetworkNeighborAL.tsv', sep='\t')

print(f"Edges: {len(edges)} | Nodes: {len(nodes)} | Coordinates: {len(coords)}")

# Significant clusters
sig_clusters = clusters[clusters['false discovery rate'] < 0.05].sort_values('false discovery rate')
print(f"Significant clusters (FDR < 0.05): {len(sig_clusters)}")

# Representative clusters (manually curated, removing redundancy)
representative_clusters = {
    'Complement/Coagulation':  'CL:18723',
    'ECM organization':        'CL:19457',
    'Secretory granule':       'CL:23410',
    'Axon guidance':           'CL:18196',
    'Synaptic adhesion/NPTX1': 'CL:22977',
    'Glycosaminoglycan':       'CL:28759',
    'Myelin/RTN4R':            'CL:23458',
    'Vesicle/NPTX2':           'CL:23280',
    'Notch/APP':               'CL:21436',
    'Cathepsin/Cystatin':      'CL:19114',
}

cluster_colors = {
    'Complement/Coagulation':  '#E74C3C',
    'ECM organization':        '#3498DB',
    'Secretory granule':       '#F39C12',
    'Axon guidance':           '#2ECC71',
    'Synaptic adhesion/NPTX1': '#9B59B6',
    'Glycosaminoglycan':       '#1ABC9C',
    'Myelin/RTN4R':            '#E67E22',
    'Vesicle/NPTX2':           '#E91E63',
    'Notch/APP':               '#607D8B',
    'Cathepsin/Cystatin':      '#795548',
}

# Extract gene lists per cluster
cluster_gene_lists = {}
gene_color_map = {}
gene_cluster_map = {}

for cat, cid in representative_clusters.items():
    row = sig_clusters[sig_clusters['#term ID'] == cid]
    if len(row) == 0:
        continue
    gene_list = [g.strip() for g in row.iloc[0]['matching proteins in your network (labels)'].split(',')]
    cluster_gene_lists[cat] = gene_list
    for gene in gene_list:
        gene_color_map[gene] = cluster_colors[cat]
        gene_cluster_map[gene] = cat

# Build network
G = nx.Graph()
for _, row in coords.iterrows():
    G.add_node(row['#node'], x=row['x_position'], y=row['y_position'])
for _, row in edges.iterrows():
    if row['#node1'] in G.nodes and row['node2'] in G.nodes:
        G.add_edge(row['#node1'], row['node2'], weight=row['combined_score'])

pos = {node: (G.nodes[node]['x'], G.nodes[node]['y']) for node in G.nodes}
unclustered_nodes = [n for n in G.nodes if n not in gene_color_map]
clustered_nodes = [n for n in G.nodes if n in gene_color_map]

# Draw network
fig, ax = plt.subplots(figsize=(16, 14))

# Unclustered edges
unc_edges = [(u, v) for u, v in G.edges
             if u not in gene_color_map or v not in gene_color_map]
nx.draw_networkx_edges(G, pos, edgelist=unc_edges, alpha=0.03, width=0.3,
                       edge_color='gray', ax=ax)

# Cluster-internal edges
for cat, gene_list in cluster_gene_lists.items():
    gs = set(gene_list)
    cat_edges = [(u, v) for u, v in G.edges if u in gs and v in gs]
    if cat_edges:
        nx.draw_networkx_edges(G, pos, edgelist=cat_edges, alpha=0.3, width=1.0,
                               edge_color=cluster_colors[cat], ax=ax)

# NPTX cross-cluster bridge edges
nptx_all = set()
for cat in ['Synaptic adhesion/NPTX1', 'Vesicle/NPTX2']:
    if cat in cluster_gene_lists:
        nptx_all.update(cluster_gene_lists[cat])

nptx_direct = [(u, v) for u, v in G.edges
               if u in ['NPTX1', 'NPTX2', 'NPTXR'] and v in ['NPTX1', 'NPTX2', 'NPTXR']]
if nptx_direct:
    nx.draw_networkx_edges(G, pos, edgelist=nptx_direct, alpha=0.8, width=3,
                           edge_color='gold', style='solid', ax=ax)

# Unclustered nodes
nx.draw_networkx_nodes(G, pos, nodelist=unclustered_nodes, node_size=15,
                       node_color='lightgray', alpha=0.3, ax=ax)

# Clustered nodes
for node in clustered_nodes:
    nx.draw_networkx_nodes(G, pos, nodelist=[node], node_size=80,
                           node_color=gene_color_map[node], edgecolors='white',
                           linewidths=0.5, alpha=0.9, ax=ax)

# NPTX family highlight
for gene in ['NPTX1', 'NPTX2', 'NPTXR']:
    if gene in pos:
        nx.draw_networkx_nodes(G, pos, nodelist=[gene], node_size=250,
                               node_color=gene_color_map.get(gene, 'gold'),
                               edgecolors='black', linewidths=2.5, ax=ax)
        ax.annotate(gene, pos[gene], fontsize=9, fontweight='bold',
                    ha='center', va='bottom', xytext=(0, 12),
                    textcoords='offset points')

# Legend
legend_patches = [mpatches.Patch(color=cluster_colors[cat], label=cat)
                  for cat in representative_clusters]
ax.legend(handles=legend_patches, loc='upper left', fontsize=8, frameon=True,
          title='Clusters', title_fontsize=9)
ax.set_title('STRING Network — PBA DEPs with Functional Clusters',
             fontsize=14, fontweight='bold')
ax.axis('off')

plt.tight_layout()
plt.savefig('string_network.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('string_network.pdf', bbox_inches='tight', facecolor='white')
plt.show()
print("Saved: string_network.png/pdf")

# NPTX2 interaction analysis
nptx2_edges = edges[(edges['#node1'] == 'NPTX2') | (edges['node2'] == 'NPTX2')]
nptx2_1st = set()
for _, row in nptx2_edges.iterrows():
    partner = row['node2'] if row['#node1'] == 'NPTX2' else row['#node1']
    nptx2_1st.add(partner)

pba_dep_set = set(pba_ci[pba_ci['is_significant']]['Gene'].dropna()) - {'nan'}
overlap_1st = nptx2_1st & pba_dep_set

print(f"\nNPTX2 1st neighbors: {len(nptx2_1st)}")
print(f"  Overlap with PBA DEPs: {len(overlap_1st)} ({len(overlap_1st)/len(nptx2_1st)*100:.1f}%)")

all_string = set(coords['#node'].unique())
expected = len(nptx2_1st) * len(pba_dep_set) / len(all_string)
print(f"  Expected (random): {expected:.1f}")
print(f"  Enrichment: {len(overlap_1st)/expected:.1f}x")

# %% [markdown]
# ---
# ## 10. SynGO Disease Stage Heatmap

# %%
# =============================================================================
# 10. SynGO Disease Stage Heatmap
# =============================================================================

# Load Perseus raw data for stage mapping
mci_raw = pd.read_csv('MCI_con_stat_PBA.txt', sep='\t')
ci_raw  = pd.read_csv('CI_con_stat_PBA.txt', sep='\t')
ad_raw  = pd.read_csv('AD_con_stat_PBA.txt', sep='\t')

mci_data = mci_raw.iloc[2:].copy().reset_index(drop=True)
ci_data  = ci_raw.iloc[2:].copy().reset_index(drop=True)
ad_data  = ad_raw.iloc[2:].copy().reset_index(drop=True)

for df_tmp, prefix in [(mci_data, 'MCI_Con'), (ci_data, 'CI_Con'), (ad_data, 'AD_Con')]:
    df_tmp[f"Student's T-test q-value {prefix}"] = pd.to_numeric(
        df_tmp[f"Student's T-test q-value {prefix}"], errors='coerce')
    df_tmp[f"Student's T-test Difference {prefix}"] = pd.to_numeric(
        df_tmp[f"Student's T-test Difference {prefix}"], errors='coerce')

# 82 SynGO genes
SYNGO_82 = [
    'PRKAR1A','PRKAR1B','AGRN','FKBP1A','NCAN','AKR1A1','FGG','SPARC',
    'VGF','GPC4','GPC6','CDH9','NRG3','LRP4','NPTX2','SRPX2','FGFR2',
    'ADAMTS4','CDH8','NFASC','NAPA','AMPH','PTN','RTN4R','SCRN1','CAPN1',
    'RMDN3','SEMA7A','PRNP','LINGO1','APP','CTBP1','CACNA2D3','GRIA4',
    'SYT11','NRXN1','NRXN3','NRXN2','CTSD','AP2A1','PENK','RAB10','SCG2',
    'IGF1','LSAMP','C1QB','C1QC','CADM3','CADM1','EFNB1','CNTNAP4','PSMB2',
    'PSMB5','PSMB6','APOE','NPTX1','CBLN3','SPARCL1','DYNLL2','ICAM5',
    'ACTN4','APLP2','CLSTN1','LMAN1','ARF1','RELN','PCDH7','UCHL1','OLFM2',
    'LRFN1','NECTIN3','NRCAM','CLSTN2','SEMA4B','NOTCH2','NRN1','ADGRL2',
    'SEMA4D','SEZ6L','CALR','FRRS1L','BCAN',
]

# Compartment mapping
COMPARTMENT_MAP = {
    'Synaptic cleft': ['APOE','NPTX1','NPTX2','CBLN3','AGRN','SPARCL1'],
    'Presynaptic active zone': ['APP','CTBP1','NAPA','CACNA2D3','GRIA4','SYT11','NRXN1','NRXN3','NRXN2'],
    'Presynaptic membrane': ['GPC4','LSAMP','C1QB','C1QC','CADM3','CADM1','EFNB1','CNTNAP4','NRXN1','CDH9'],
    'Neuronal dense core vesicle': ['SCG2','APP','PENK','IGF1'],
    'Postsynaptic density': ['DYNLL2','ARF1','CAPN1','RELN','PCDH7','UCHL1','OLFM2','LRFN1','NECTIN3','GRIA4','NRCAM','CLSTN2','CLSTN1','SEMA4B','NOTCH2'],
    'Postsynaptic membrane': ['LSAMP','C1QB','C1QC','CADM1','CDH9','ADGRL2','NRCAM','SEMA4D','SEZ6L'],
    'Postsynaptic endocytic zone': ['AP2A1','NRN1','AMPH'],
}


def find_gene_best(df_tmp, gene, q_col):
    """Find gene in Perseus data, selecting most significant hit if duplicated."""
    matches = df_tmp[df_tmp['Genes'] == gene]
    if len(matches) == 0:
        matches = df_tmp[df_tmp['Genes'].str.contains(
            f'^{gene};|;{gene}$|;{gene};|^{gene}$', na=False, regex=True)]
    if len(matches) == 0:
        return None
    if len(matches) == 1:
        return matches.iloc[0]
    return matches.loc[matches[q_col].idxmin()]


# Map disease stages
stage_data = []
for gene in SYNGO_82:
    row = {'Gene': gene}
    # Assign compartment
    comp_name = 'Unspecified'
    for comp, gene_list in COMPARTMENT_MAP.items():
        if gene in gene_list:
            comp_name = comp
            break
    row['Compartment'] = comp_name

    for stage, df_tmp, prefix in [
        ('MCI', mci_data, 'MCI_Con'),
        ('AD', ad_data, 'AD_Con'),
    ]:
        q_col = f"Student's T-test q-value {prefix}"
        fc_col = f"Student's T-test Difference {prefix}"
        result = find_gene_best(df_tmp, gene, q_col)
        if result is not None:
            row[f'{stage}_qval'] = result[q_col]
            row[f'{stage}_log2FC'] = result[fc_col]
        else:
            row[f'{stage}_qval'] = np.nan
            row[f'{stage}_log2FC'] = np.nan

    # Determine earliest significant stage
    mci_sig = row.get('MCI_qval', 1) < 0.05
    ad_sig = row.get('AD_qval', 1) < 0.05
    if mci_sig:
        row['Earliest'] = 'MCI'
    elif ad_sig:
        row['Earliest'] = 'AD'
    else:
        row['Earliest'] = 'NS'
    stage_data.append(row)

df_stage = pd.DataFrame(stage_data)
df_sorted = df_stage.sort_values(['Compartment', 'Earliest', 'MCI_log2FC']).reset_index(drop=True)

print(f"SynGO proteins mapped: {len(df_sorted)}")
print(f"Earliest stage: {df_sorted['Earliest'].value_counts().to_dict()}")

# %% [markdown]
# ---
# ## 11. Clinical Correlation Analysis

# %%
# =============================================================================
# 11. Clinical Correlation — DEP × Cognitive Scores
# =============================================================================

from scipy import stats
from statsmodels.stats.multitest import multipletests

# Load data
ci_raw2 = pd.read_csv('CI_con_stat_PBA.txt', sep='\t')
ci_data2 = ci_raw2.iloc[2:].copy().reset_index(drop=True)

numeric_cols = [col for col in ci_data2.columns
                if col not in ['Genes', 'Protein.Group', 'Protein.Ids',
                               'Protein.Names', 'First.Protein.Description',
                               "Student's T-test Significant CI_Con"]]
for col in numeric_cols:
    ci_data2[col] = pd.to_numeric(ci_data2[col], errors='coerce')

ci_data2_sig = ci_data2[ci_data2["Student's T-test Significant CI_Con"] == "+"].copy()
print(f"Significant DEPs: {len(ci_data2_sig)}")

# Gene separation
rows_expanded = []
for _, row in ci_data2_sig.iterrows():
    for gene in str(row['Genes']).split(';'):
        gene = gene.strip()
        if gene and gene != 'nan':
            new_row = row.copy()
            new_row['Genes'] = gene
            rows_expanded.append(new_row)

df_expanded = pd.DataFrame(rows_expanded).reset_index(drop=True)
df_expanded = df_expanded.drop_duplicates(subset='Genes', keep='first')
print(f"After gene expansion + dedup: {len(df_expanded)}")

# Identify sample columns and clinical scores
# (This section requires specific column structure from your Perseus output)
# Adapt column names as needed for MMSE, DRS scores

print("\nClinical correlation analysis ready.")
print("Adapt sample/score column names to your specific data structure.")

# %% [markdown]
# ---
# ## 12. Biomarker Classification Pipeline
#
# > **Note:** Requires additional packages:
# > ```
# > pip install xgboost lightgbm catboost scikit-learn
# > ```

# %%
# =============================================================================
# 12. Biomarker Classification — Repeated Stratified K-fold
# =============================================================================

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve, auc
from sklearn.decomposition import PCA

# Classifier definitions
CLASSIFIERS = {
    'LR_L1': lambda: LogisticRegression(penalty='l1', solver='saga', max_iter=5000, C=0.1),
    'RF': lambda: RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
    'SVM': lambda: SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    'GBDT': lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
    'ExtraTrees': lambda: ExtraTreesClassifier(n_estimators=200, max_depth=5, random_state=42),
    'DecisionTree': lambda: DecisionTreeClassifier(max_depth=5, random_state=42),
}

# Optionally add XGBoost, LightGBM, CatBoost
try:
    import xgboost as xgb
    CLASSIFIERS['XGBoost'] = lambda: xgb.XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        use_label_encoder=False, eval_metric='logloss', random_state=42,
    )
except ImportError:
    print("XGBoost not available")

try:
    from catboost import CatBoostClassifier
    CLASSIFIERS['CatBoost'] = lambda: CatBoostClassifier(
        iterations=100, depth=3, learning_rate=0.1, verbose=0, random_seed=42,
    )
except ImportError:
    print("CatBoost not available")

CLF_COLORS = {
    'CatBoost': '#E74C3C', 'GBDT': '#3498DB', 'XGBoost': '#2ECC71',
    'RF': '#F39C12', 'DecisionTree': '#9B59B6', 'ExtraTrees': '#1ABC9C',
    'LR_L1': '#E67E22', 'SVM': '#34495E',
}


def repeated_kfold_classification(X, y, gene_names, dataset_name,
                                   n_splits=5, n_repeats=10,
                                   feature_ks=[3, 5, 10, 15, 25, 50]):
    """Run repeated stratified k-fold classification with multiple classifiers."""
    import time
    t0 = time.time()
    feature_ks = [k for k in feature_ks if k <= X.shape[1]]
    scaler = StandardScaler()

    # Feature ranking (Mann-Whitney U per feature)
    from scipy.stats import mannwhitneyu
    pvals = []
    for j in range(X.shape[1]):
        try:
            _, p = mannwhitneyu(X[y == 0, j], X[y == 1, j], alternative='two-sided')
        except Exception:
            p = 1.0
        pvals.append(p)
    rank_idx = np.argsort(pvals)

    results = {}
    for clf_name, clf_fn in CLASSIFIERS.items():
        results[clf_name] = {}
        for k in feature_ks:
            top_idx = rank_idx[:k]
            X_sub = X[:, top_idx]

            rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
            fold_aucs = []
            for train_idx, test_idx in rskf.split(X_sub, y):
                X_tr = scaler.fit_transform(X_sub[train_idx])
                X_te = scaler.transform(X_sub[test_idx])
                clf = clf_fn()
                clf.fit(X_tr, y[train_idx])
                if hasattr(clf, 'predict_proba'):
                    proba = clf.predict_proba(X_te)[:, 1]
                else:
                    proba = clf.decision_function(X_te)
                fold_aucs.append(roc_auc_score(y[test_idx], proba))

            results[clf_name][k] = {
                'auc': fold_aucs,
                'mean': np.mean(fold_aucs),
                'std': np.std(fold_aucs),
            }
        print(f"  {clf_name}: best AUC = {max(r['mean'] for r in results[clf_name].values()):.3f}")

    elapsed = time.time() - t0
    print(f"\n{dataset_name} completed in {elapsed:.0f}s")
    return results


# SynGO gene set for annotation
SYNGO_82_SET = set(SYNGO_82)

print("Biomarker classification pipeline defined.")
print("Call repeated_kfold_classification(X, y, gene_names, 'PBA Con vs CI') to run.")
print("Prepare X (sample × feature matrix), y (labels), and gene_names from your data.")

# %% [markdown]
# ---
# ## Visualization Helpers for Biomarker Results

# %%
# =============================================================================
# Visualization: ROC, Feature Importance, Radar, AUC vs k
# =============================================================================

def plot_roc_curves(X, y, top_genes_idx, gene_names, title='ROC Curves',
                    n_splits=5, n_repeats=10):
    """Plot ROC curves for all classifiers using top features."""
    X_sub = X[:, top_genes_idx]
    scaler = StandardScaler()
    mean_fpr = np.linspace(0, 1, 100)

    fig, ax = plt.subplots(figsize=(8, 7))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    for clf_name, clf_fn in CLASSIFIERS.items():
        tprs = []
        for train_idx, test_idx in rskf.split(X_sub, y):
            X_tr = scaler.fit_transform(X_sub[train_idx])
            X_te = scaler.transform(X_sub[test_idx])
            clf = clf_fn()
            clf.fit(X_tr, y[train_idx])
            if hasattr(clf, 'predict_proba'):
                proba = clf.predict_proba(X_te)[:, 1]
            else:
                proba = clf.decision_function(X_te)
            fpr, tpr, _ = roc_curve(y[test_idx], proba)
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            tprs[-1][0] = 0.0

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(mean_fpr, mean_tpr)
        ax.plot(
            mean_fpr, mean_tpr,
            color=CLF_COLORS.get(clf_name, 'gray'),
            linewidth=2, label=f'{clf_name} (AUC={mean_auc:.3f})',
        )

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def plot_feature_importance(importance, gene_names, top_n=15, title='Feature Importance'):
    """Horizontal bar plot of top feature importances."""
    ranked_idx = np.argsort(importance)[::-1][:top_n]
    top_genes = gene_names[ranked_idx]
    top_imp = importance[ranked_idx]
    top_rel = (top_imp / top_imp.sum()) * 100

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [COLORS['syngo'] if g in SYNGO_82_SET else '#3498DB' for g in top_genes]

    ax.barh(range(top_n), top_rel[::-1], color=colors[::-1], edgecolor='white', linewidth=1.5)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_genes[::-1], fontsize=10, fontweight='bold')
    ax.set_xlabel('Relative Importance (%)', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')

    legend_elements = [
        mpatches.Patch(facecolor=COLORS['syngo'], label='SynGO Synaptic'),
        mpatches.Patch(facecolor='#3498DB', label='Non-synaptic'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig


def plot_auc_vs_features(results, feature_ks, title='AUC vs Number of Features'):
    """Line plot of AUC across different feature counts."""
    fig, ax = plt.subplots(figsize=(10, 6))

    markers = {'CatBoost': 's', 'GBDT': 'D', 'XGBoost': '^', 'RF': 'o',
               'DecisionTree': 'v', 'ExtraTrees': 'P', 'LR_L1': 'X', 'SVM': '*'}

    for clf_name in results:
        aucs = [results[clf_name][k]['mean'] for k in feature_ks if k in results[clf_name]]
        stds = [results[clf_name][k]['std'] for k in feature_ks if k in results[clf_name]]
        ks = [k for k in feature_ks if k in results[clf_name]]

        ax.errorbar(
            ks, aucs, yerr=stds,
            color=CLF_COLORS.get(clf_name, 'gray'),
            marker=markers.get(clf_name, 'o'),
            linewidth=2, capsize=3, markersize=6, label=clf_name,
        )

    ax.set_xlabel('Number of Features', fontsize=12)
    ax.set_ylabel('AUC', fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig


print("Visualization helpers defined.")
print("Usage: plot_roc_curves(X, y, top_idx, genes, 'Title')")
