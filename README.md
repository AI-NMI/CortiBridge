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

<!-- 【位置 1：放置 framework.png — 模型整体架构总览图】 -->
<p align="center">
  <img src="assets/framework.png" width="95%" alt="CortiBridge Framework Overview">
</p>

**CortiBridge** is a modular multi-expert framework for zero-shot ($K=0$) and few-shot ($K>0$) cross-subject fMRI visual encoding that decouples population-level response modeling from low-dimensional target adaptation:

1. **Dual-Coordinate Response Module (DCRM):** Frozen semantic (`EVA02-CLIP-L`) and reconstructive (`MAE ViT-L`) backbones extract spatial tokens from Transformer blocks `6, 12, 24`. Layer-specific projectors aggregate these tokens into compact embeddings and map them into two 64-dimensional response coordinate spaces—atlas-anchored `A-64` (via truncated SVD) and functionally aligned `F-64` (via generalized orthogonal Procrustes alignment)—before decoding them into comparable predictions ($P_{\mathrm{EVA}}, P_{\mathrm{MAE}}$) over **134 visual parcels**.
2. **Cross-Fitted Response Gating (CFRG):** Learns image- and functional-network-dependent fusion weights from source-side subject-out-of-fold predictions (`4+3` subject splits on NSD; `3-fold LOSO` on BOLD5000) to form the population response estimate $P = P_{\mathrm{EVA}} + g^{\mathrm{MAE}}(x) \odot P_{\mathrm{MAE}}$.
3. **Individual Residual Adaptation (IRA):** Keeps all upstream visual encoders, DCRM mappings, and CFRG parameters completely frozen at deployment. For $K=0$, CortiBridge outputs $P$ directly; for $K>0$, IRA fits a rank-$r$ ($r=\min(32, K_{\mathrm{fit}}-1)$) ridge-regularized linear residual correction in the 134-parcel space with source-residual directional shrinkage and parcel-wise calibration (~7.34 ms median CPU runtime at $K=100$).

<details>
<summary><b>Click to expand detailed module diagrams (Response Space, DCRM, and IRA)</b></summary>
<br>

<!-- 【位置 2：放置 re.png — 双响应坐标空间构建图】 -->
<p align="center">
  <img src="assets/re.png" width="85%" alt="Response Space Construction"><br>
  <em><b>Figure A:</b> Dual response-coordinate construction (<code>A-64</code> via truncated SVD and <code>F-64</code> via orthogonal Procrustes alignment).</em>
</p>

<!-- 【位置 3：放置 DCRM.png — DCRM 模块内部结构图】 -->
<p align="center">
  <img src="assets/DCRM.png" width="92%" alt="DCRM Architecture"><br>
  <em><b>Figure B:</b> Dual-Coordinate Response Module (DCRM) token projection and dual decoding.</em>
</p>

<!-- 【位置 4：放置 IRA.png — IRA 训练与推理结构图】 -->
<p align="center">
  <img src="assets/IRA.png" width="92%" alt="IRA Training and Inference"><br>
  <em><b>Figure C:</b> Individual Residual Adaptation (IRA) training and test-time inference.</em>
</p>

</details>

---
