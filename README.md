# CortiBridge: Response-Space Multi-Expert Learning for Few-Shot Cross-Subject Visual Encoding

<p align="center">
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg" alt="PyTorch"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776ab.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

<p align="center">
  <b>Zhigang Wu<sup>1</sup>, Yu Fu<sup>1,3,*</sup>, Chuliang Guo<sup>2</sup>, Jianchao Xi<sup>1</sup>, Zhijun Yao<sup>1</sup></b><br>
  <sup>1</sup>School of Artificial Intelligence, Lanzhou University &nbsp;|&nbsp;
  <sup>2</sup>Ningbo Customs Technology Center &nbsp;|&nbsp;
  <sup>3</sup>Zhangjiang Institute, Fudan University
</p>

## Model Overview

<p align="center">
  <img src="assets/framework.png" width="95%" alt="CortiBridge Framework Overview">
</p>

**CortiBridge** is a modular multi-expert framework for zero-shot ($K=0$) and few-shot ($K>0$) cross-subject fMRI visual encoding that decouples population-level response modeling from subject-specific residual calibration. Across unseen target subjects, all upstream visual backbones, response projections, and gating parameters remain completely frozen.

### 1. Dual Response-Space Construction (`A-64` & `F-64`)

<p align="center">
  <img src="assets/re.png" width="85%" alt="Response Space Construction">
</p>

To reconcile heterogeneous visual representations in a shared neural geometry, we construct two complementary 64-dimensional response coordinate spaces from standardized source-subject parcel responses on shared training stimuli:
- **Atlas-Anchored Coordinates (`A-64`):** Obtained by projecting standardized source responses onto the leading 64 right singular vectors via truncated SVD, preserving common parcel indexing across subjects.
- **Functionally Aligned Coordinates (`F-64`):** Initialized from `A-64` and refined via 10 iterations of generalized orthogonal Procrustes alignment to account for fine-grained inter-subject functional topography shifts.

### 2. Dual-Coordinate Response Module (DCRM) & Cross-Fitted Gating (CFRG)

<p align="center">
  <img src="assets/DCRM.png" width="92%" alt="DCRM Architecture">
</p>

- **DCRM:** Frozen semantic (`EVA02-CLIP-L`) and reconstructive (`MAE ViT-L`) encoders extract spatial tokens from Transformer blocks `6, 12, 24`. Layer-specific projectors pool these tokens into 1024-dimensional embeddings, average them across layers into $H$, and map $H$ into `A-64` and `F-64` via trainable projections ($W_A, W_F$). Frozen SVD-based (`A decoder`) and ridge-fitted (`F decoder`) decoders project both views into **134 visual parcels**, combined via source-validated parcel weights $\lambda$ to yield $P_{\mathrm{EVA}}$ and $P_{\mathrm{MAE}}$.
- **CFRG:** Learns image- and functional-network-dependent fusion weights from source-side subject-out-of-fold predictions (`4+3` splits on NSD; `3-fold LOSO` on BOLD5000) to form the population response estimate $P = P_{\mathrm{EVA}} + g^{\mathrm{MAE}}(x) \odot P_{\mathrm{MAE}}$.

### 3. Individual Residual Adaptation (IRA)

<p align="center">
  <img src="assets/IRA.png" width="92%" alt="IRA Training and Inference">
</p>

- **Zero-Shot ($K=0$):** IRA is bypassed and CortiBridge directly outputs the source-trained population prediction $P$.
- **Few-Shot ($K>0$):** Using standardized target support pairs $(P_K, T_K)$ and residuals $R_K = T_K - P_K$, IRA fits a low-rank ridge regressor $W_K$ within the top-$r$ ($r = \min(32, K_{\mathrm{fit}}-1)$) right singular subspace $V_r$ of $P_K$. At inference, standardized test predictions $P$ pass through $d_K = P V_r W_K^T$, source-informed directional shrinkage ($\alpha, \beta$), and parcel-wise calibration $\gamma$ in **~7.34 ms** median CPU runtime ($K=100$) without accessing target ground-truth responses.

---
