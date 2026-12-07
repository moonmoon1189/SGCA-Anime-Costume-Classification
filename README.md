# SGCA-Anime-Costume-Classification

PyTorch implementation of **Structure-Sensitive Cross-Modal Feature Transformation and Robust Classification for Stylized Costume Images (SGCA)**.

## Overview

In stylized visual domains such as anime-style illustrations, comics, ink wash paintings, and low-polygon 3D renderings, extreme artistic stylization introduces non-linear geometric distortions and non-realistic color distributions that degrade standard vision-language representations. The SGCA framework addresses this domain shift through two core mechanisms:

1. **Structure-Sensitive Feature Transformation (`sgca_project/models.py`)**: Embedded between a frozen CLIP ViT-L/14 visual encoder and cross-attention layers, this module combines an orthogonally-regularized linear projection ($\lambda_3 = 0.1$) with Sobel edge-prior spatial modulation ($75\text{th}$ percentile gradient thresholding and Gaussian smoothing) to preserve fundamental garment silhouettes while attenuating non-structural artistic textures.
2. **Semantic-Guided Cross-Attention (`sgca_project/models.py`, `sgca_project/prompt_templates.json`)**: An external directed historical costume knowledge graph ($8,547$ style entity nodes, $3,292$ cultural attribute nodes, and $38,416$ semantic relation edges across $213$ fine-grained variations) is serialized via depth-2 breadth-first search into structured prompts ($M = 77$ tokens) and fused with structural visual tokens ($N = 196$) across $4$ stacked cross-attention layers ($H = 8$ heads, $d = 1024$).

## Repository Structure

```text
SGCA-Anime-Costume-Classification/
├── README.md
└── sgca_project/
    ├── data_filter.py                      # Cultural tag & resolution filtering and group-split pipeline
    ├── models.py                           # Visual/text projectors, structure-sensitive transform, and 4-layer SGCA
    ├── losses.py                           # Multi-positive contrastive loss, class-balanced focal loss, and orthogonal penalty
    ├── train.py                            # Mixed-precision training with deterministic seeds and cosine annealing
    ├── inference.py                        # Parallel 5-paradigm scoring and MSP-based OOD rejection (delta_ood = 0.65)
    ├── plot_cross_set_similarity.py        # Cross-split cosine similarity CDF and histogram verification
    ├── tag_dictionary.json                 # Complete 524-entity normalized cultural tag dictionary (T_culture)
    ├── knowledge_graph_schema.json         # Directed and symmetric relation schema definition
    ├── knowledge_graph_triplets_sample.tsv # Representative validated knowledge graph triplets across all 5 paradigms
    ├── prompt_templates.json               # Structured cultural prompt serialization templates
    └── requirements.txt                    # Python environment dependencies
```

## Environment Setup

Tested on Python 3.10+ with PyTorch 2.1.0 and CUDA 12.1:

```bash
git clone https://github.com/moonmoon1189/SGCA-Anime-Costume-Classification.git
cd SGCA-Anime-Costume-Classification/sgca_project
pip install -r requirements.txt
```

## Dataset Card & Reproduction Protocol

### 1. Primary Stylized Costume Benchmark (Danbooru2021)
- **Source & Access Window**: Public non-realistic illustrations indexed in Danbooru2021 (`https://gwern.net/danbooru2021`), queried between March 2024 and June 2024 under non-commercial scholarly evaluation terms.
- **Sequential Filtering Pipeline (`sgca_project/data_filter.py`)**:
  - **Raw Candidate Pool**: $226,650$ initial images matching domain queries.
  - **Cultural Tag Thresholding ($\theta_{\text{tag}} \ge 3$)**: Removed $84,100$ images with fewer than $3$ normalized tags in `sgca_project/tag_dictionary.json` ($524$ verified entities), retaining $142,550$.
  - **Physical Resolution Thresholding ($\theta_{\text{res}}$)**: Removed $44,990$ images below $512 \times 512$ pixel area or $512$-pixel shortest edge, retaining $97,560$.
  - **Composite Hybrid Adjudication**: Removed $8,000$ multi-paradigm hybrid images where no single paradigm accounted for over $60\%$ of segmented garment pixel area, yielding **$89,560$** qualified images.
- **Leakage-Controlled Group Partitioning**: Stratified integer bin-packing across **$12,480$** intact clusters (grouped sequentially by intellectual property copyright tags, illustrator identifiers, character names, and visual graph components with perceptual hash Hamming distance $< 4$ or DINOv2 ViT-L/14 cosine similarity $> 0.85$):

| Stylized Costume Paradigm | Target Core Tags | Raw Hits | Cleaned Samples | Train (70%) | Validation (10%) | Test (20%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Han & Tang** | Jiaoling Youren, Qixiong Ruqun, Pibo | 45,210 | 18,540 | 12,978 | 1,854 | 3,708 |
| **Wafu Traditional** | Kimono, Hakama | 68,900 | 25,600 | 17,920 | 2,560 | 5,120 |
| **Victorian** | Corset, Pannier, Lace Edge | 52,340 | 21,120 | 14,784 | 2,112 | 4,224 |
| **Nomadic** | Animal Fur, Irregular Cut, Woven Pattern | 21,500 | 8,900 | 6,230 | 890 | 1,780 |
| **Cyber/Wasteland** | Techwear, Asymmetric Stitching | 38,700 | 15,400 | 10,780 | 1,540 | 3,080 |
| **Overall** | — | **226,650** | **89,560** | **62,692** | **8,956** | **17,912** |

### 2. Expert Gold Standard & Cross-Domain Evaluation Sets
- **Expert Gold Standard Subset**: $1,000$ test images ($200$ per paradigm) independently annotated under blind protocols by three domain experts in digital humanities and fashion history (Fleiss' $\kappa = 0.82$, metadata-expert alignment rate $= 92.5\%$).
- **Unseen Art-Style Generalization Benchmark**: $2,000$ external illustrations ($100$ per art style $\times$ paradigm cell) across **Ink Wash**, **Pixel Art**, **Rough Sketch**, and **Low-Poly 3D** sourced from ArtStation and Pixiv between March 2024 and June 2024 with maximum training cosine similarity $< 0.80$.
- **Open-Set Out-of-Distribution Sets**: $1,000$ Far-OOD non-costume images (landscapes, architecture, modern business attire) and $1,000$ Near-OOD non-target garments (gothic dresses, steampunk garments, fantasy armor, ceremonial uniforms with $< 40\%$ structural overlap).

### 3. Execution Workflow
Configure local data paths and hyperparameters inside the respective Python modules in `sgca_project/` before running each stage:
1. **Data Filtering & Group Splitting**: Execute `python data_filter.py` using `sgca_project/tag_dictionary.json` to filter raw metadata records and construct leakage-free splits.
2. **Model Training**: Execute `python train.py` with `sgca_project/knowledge_graph_schema.json` and `sgca_project/prompt_templates.json` under mixed precision (loss weights $\lambda_1 = 0.4$, $\lambda_2 = 0.6$, $\lambda_3 = 0.1$, AdamW learning rate $2 \times 10^{-5}$).
3. **Evaluation & OOD Rejection**: Execute `python inference.py` with validation confidence threshold $\delta_{\text{ood}} = 0.65$ to compute closed-set classification metrics and open-set rejection curves.
4. **Cross-Split Similarity Audit**: Execute `python plot_cross_set_similarity.py` to reproduce the maximum cosine similarity cumulative distribution curves across partitions.

## Data Availability, Copyright Compliance & Takedown Policy

To respect creator copyrights and platform redistribution terms of service (Danbooru2021, ArtStation, and Pixiv), raw graphic binaries are not redistributed in this repository. All museum ontology records integrated into the external knowledge graph (The Palace Museum Digital Cultural Relics Database, China National Silk Museum, The Metropolitan Museum of Art Open Access CC0, Europeana Fashion CC-BY, and Google Arts & Culture Fashion Project descriptive metadata) were collected between March 2024 and June 2024 strictly for non-commercial scholarly research.

This public repository archives the complete source codebase, the 524-entity normalized cultural tag dictionary (`sgca_project/tag_dictionary.json`), the graph relation schema (`sgca_project/knowledge_graph_schema.json`), structured prompt templates (`sgca_project/prompt_templates.json`), and representative validated knowledge graph triplets (`sgca_project/knowledge_graph_triplets_sample.tsv`). Full-scale knowledge graph edge dumps ($38,416$ triplets) and non-graphic public record identifier manifests are available from the corresponding author upon reasonable academic request.

**Takedown Mechanism**: Any original artist, creator, or rights holder who wishes to request the removal of specific public record identifiers or perceptual hashes referenced in the reproduction metadata may submit a request via GitHub Issues or contact the repository maintainer directly for prompt removal.
