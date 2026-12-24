# Dataset Analysis Report

**Source Repository:** https://github.com/Sanvitha174/Mars-Shot-X-Dataset- (branch: `main`)  
**Inspection Method:** GitHub REST API recursive tree inspection (5,717 entries, `truncated: false`)  
**Inspection Date:** 2026-12-23  

## 1. Repository Summary

| Property | Observed Value |
| --- | --- |
| Repository Visibility | Public |
| Default Branch | `main` |
| Repository Size (GitHub metadata) | ~120.89 MB (120,888 KB) |
| Total Uncompressed Blob Size | ~132.45 MB |
| Total Directories | 5 (`Training` + 4 class folders) |
| Total Files | 5,712 |
| File Format(s) | `.jpg` only (100% of files) |
| Non-Image / Metadata / Mask Files | None detected |
| README / CSV / JSON / Manifest | None detected |
| License | **None specified** (`license: null` in GitHub metadata) |

## 2. Directory Structure

```text
Mars-Shot-X-Dataset-/
└── Training/
    ├── glioma/        (1,321 .jpg files)
    ├── meningioma/    (1,339 .jpg files)
    ├── notumor/       (1,595 .jpg files)
    └── pituitary/     (1,457 .jpg files)
```

No `Testing/` or `Validation/` directory exists in the repository.

## 3. Class Distribution

| Class | Count | Share (%) | File Size Min | File Size Max | Total Size |
| --- | ---: | ---: | ---: | ---: | ---: |
| `glioma` | 1,321 | 23.13% | 10,881 B | 32,235 B | 24.89 MB |
| `meningioma` | 1,339 | 23.44% | 4,919 B | 233,049 B | 30.31 MB |
| `notumor` | 1,595 | 27.92% | 3,475 B | 727,906 B | 34.17 MB |
| `pituitary` | 1,457 | 25.51% | 10,620 B | 252,827 B | 43.08 MB |
| **Total** | **5,712** | **100.00%** | **3,475 B** | **727,906 B** | **132.45 MB** |

Class imbalance is mild (`max / min = 1.21x`). Standard cross-entropy with optional class weighting and stratified splitting is appropriate.

## 4. Data Modality, Labels & File Characteristics

- **Dimensionality:** 2D JPEG images (not 3D NIfTI/DICOM volumes).
- **Segmentation Masks:** **None.** Only folder-level classification labels exist (`glioma`, `meningioma`, `notumor`, `pituitary`).
- **Patient Identifiers:** **Not present.** Filename patterns are generic class-indexed names:
  - `Tr-gl_#.jpg` (1,311), `Tr-glTr_#.jpg` (10)
  - `Tr-me_#.jpg` (1,329), `Tr-meTr_#.jpg` (10)
  - `Tr-no_#.jpg` (1,585), `Tr-noTr_#.jpg` (10)
  - `Tr-pi_#.jpg` (1,447), `Tr-piTr_#.jpg` (10)
- **Unique Filenames:** 5,712 / 5,712 (no duplicate basenames).
- **Zero-byte / Tiny (<1 KB) Files:** 0 detected from GitHub tree metadata.
- **Pixel-level Corruption / Dimensions / Color Mode:** Not inspected locally during setup because the repository was not downloaded into the workspace. Full pixel decoding, corrupt-file checks, resolution histograms, channel checks, and MD5 exact-duplicate checks are implemented in `ai/notebooks/01_dataset_exploration.ipynb`.

## 5. Supported Task & Modeling Implications

- **Supported task:** 4-class 2D brain MRI image classification (`glioma`, `meningioma`, `notumor`, `pituitary`), plus a derived binary screening flag (`is_abnormal` when predicted class != `notumor` and `1 - P(notumor)` meets threshold).
- **Not supported by this dataset:**
  - Pixel-level tumor/lesion **segmentation** (no ground-truth masks).
  - True 3D volumetric anomaly localization (images are standalone 2D JPEGs without slice coordinates or affine headers).
  - Verified patient-level cross-validation (no patient IDs).
- **Recommended architecture:** 2D CNN transfer learning (`ResNet18` default for fast training/CPU inference; `EfficientNet-B0` supported as an option).

## 6. Key Limitations & Data Leakage Risk

1. **No Patient IDs:** Random or stratified splitting of individual 2D images cannot guarantee that multiple slices from the same patient do not appear in both training and test sets. Metrics reported on a random/stratified split may overestimate real-world generalization.
2. **Exact/Near-Duplicate Risk:** The presence of `Tr-xxTr_#.jpg` prefixes alongside `Tr-xx_#.jpg` suggests mixed naming sources. Deduplication via SHA-256/MD5 (implemented in `02_data_preprocessing.ipynb`) should be run before splitting.
3. **Wide File Size Variance:** `notumor` ranges from 3.4 KB to 727.9 KB, suggesting heterogeneous resolutions, MRI sequences, or compression levels. Resizing and consistent normalization are mandatory.
4. **No Explicit License:** No `LICENSE` file is attached to the GitHub repository. Verify upstream dataset licensing and usage restrictions before public redistribution or commercial use.
5. **Research/Hackathon Prototype Only:** Model outputs must never be presented as confirmed clinical diagnoses.
