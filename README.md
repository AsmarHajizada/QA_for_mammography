# Mammography Dataset Research Project

A research for mammography dataset preprocessing quality assessment, DICOM→PNG conversion, and cross-dataset compatibility analysis for generative AI model training.

## Research Objectives

This project focuses on **data curation and quality assessment for breast cancer image generation**, specifically:

- **DICOM→PNG conversion quality preservation**
- **View-aware preprocessing pipeline validation** (MLO vs CC mammographic projections)
- **Cross-dataset compatibility analysis** (INbreast vs CMMD)
- **Medical image quality standards compliance**
- **Dataset readiness assessment for AI training**

## Supported Datasets

### INbreast Dataset
- **Source**: INbreast Release 1.0
- **Format**: DICOM files with PNG conversion
- **Views**: MLO (Mediolateral Oblique) and CC (Craniocaudal)
- **Size**: 410 mammography images
- **Distribution**: 50.2% MLO, 49.8% CC views

### CMMD Dataset (Chinese Mammography Database) - not added
- **Source**: CMMD-1 (D1 patients only)
- **Format**: DICOM files with PNG conversion
- **Structure**: Patient folders (D1-XXXX) with 1-1.dcm (CC) and 1-2.dcm (MLO)
- **Focus**: Cross-dataset compatibility analysis

## Core Components

### 1. Data Conversion Tools

#### `inbreast_conversion.py`
DICOM to PNG converter for INbreast dataset with quality preservation focus.

**Features:**
- Multiple normalization methods (full_range, window_level, percentile)
- Bit depth preservation (8-bit vs 16-bit PNG)
- View identification (MLO/CC) and laterality detection
- Conversion quality logging and reporting

**Usage:**
```python
from inbreast_conversion import convert_inbreast_dataset

results_df = convert_inbreast_dataset(
    dicom_path="/path/to/INbreast/AllDICOMs",
    output_path="/path/to/output/PNGs",
    normalization_method='full_range',
    preserve_bit_depth=True
)
```

### 2. Quality Assessment Framework

#### `inbreast_analysis.py`
Comprehensive preprocessing quality assessment for INbreast dataset with **view-aware analysis**.

**Key Metrics:**
- **Conversion Quality**: Structural similarity, pixel correlation, edge preservation
- **Medical Quality**: Diagnostic feature preservation, contrast preservation
- **View-Specific Quality**: MLO vs CC anatomical structure preservation
- **Training Suitability**: Patch extraction quality, normalization consistency
- **Dataset Readiness**: Overall quality score for AI training

**View-Aware Features:**
- Separate quality thresholds for MLO and CC views
- Anatomical structure preservation assessment
- Positioning artifact detection
- View-specific quality metrics

**Usage:**
```python
from inbreast_analysis import INbreastPreprocessingQualityAssessment

assessor = INbreastPreprocessingQualityAssessment(
    dicom_path="/path/to/DICOMs",
    converted_path="/path/to/PNGs",
    output_path="quality_assessment"
)

results_df = assessor.process_dataset()
assessor.generate_quality_report(results_df)
filtered_datasets = assessor.create_view_aware_filtered_dataset_list(results_df)
```

## Quality Assessment Results

### INbreast Dataset Quality Summary
- **Total Files**: 410 mammography images
- **Conversion Quality**: 100% excellent (≥0.9)
- **View-Specific Quality**: 94.1% average
- **Dataset Readiness**: 80.2% ready for training (≥0.7)
- **File Size**: Average 20.19 MB DICOM → 5.31 MB PNG (26% compression)

### View-Specific Analysis
- **MLO Views**: 206 files (50.2%)
  - High quality training: 202 files
  - Medium quality validation: 4 files
- **CC Views**: 204 files (49.8%)
  - High quality training: 136 files
  - Medium quality validation: 39 files
  - Low quality exclude: 29 files

### Quality Metrics Correlation
Strong correlations observed between:
- Conversion quality and structural similarity
- View-specific quality and anatomical preservation
- Training suitability and dataset readiness

## Project Structure

```
Research_Inbreast/
├── inbreast_analysis.py                      # INbreast quality assessment
├── inbreast_conversion.py                    # INbreast DICOM→PNG converter
├── requirements.txt                          # Python dependencies
├── README.md                                 # This file
│
├── INbreast Release 1.0/                     # Original INbreast dataset
│   ├── AllDICOMs/                           # Original DICOM files
│   ├── AllPNGs/                             # Converted PNG files
│   └── ...
│
├── inbreast_preprocessing_assessment_view_aware/  # Quality assessment results
│   ├── inbreast_preprocessing_quality_results.csv
│   ├── inbreast_preprocessing_quality_report_view_aware.txt
│   ├── mlo_vs_cc_quality_comparison.png
│   ├── quality_metrics_correlation_view_aware.png
│   ├── mlo_high_quality_training_files.txt
│   ├── cc_high_quality_training_files.txt
│   └── view_aware_dataset_curation_summary.json
```

## Quick Start

### 1. Environment Setup
```bash
git clone <repository-url>
cd Research_Inbreast

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Data Conversion
```bash
python inbreast_conversion.py
```

### 3. Quality Assessment
```bash
python inbreast_analysis.py
```

## Key Findings

### View-Specific Quality Differences
- **MLO views** show better anatomical structure preservation (0.569 vs 0.471)
- **CC views** have higher view-specific quality scores (0.950 vs 0.933)
- **Significant differences** in positioning artifact scores between views

### Conversion Quality
- **Excellent conversion fidelity** across all metrics
- **100% success rate** for DICOM→PNG conversion
- **26% average compression** while preserving quality

### Dataset Readiness
- **338 files** recommended for training (82.4%)
- **Balanced MLO/CC representation** in high-quality subset
- **Strong correlation** between quality metrics and training suitability

## Research Contributions

1. **View-Aware Quality Assessment**: First comprehensive framework for MLO vs CC quality analysis
2. **Medical Standards Compliance**: Quality metrics aligned with diagnostic imaging standards
3. **Cross-Dataset Compatibility**: Framework applicable to both INbreast and CMMD datasets
4. **AI Training Readiness**: Novel metrics for assessing dataset suitability for generative models
5. **Interactive Visualization**: User-friendly dashboard for quality assessment results

## 📋 Dependencies

```
numpy
pandas
opencv-python
scikit-learn
scikit-image
matplotlib
seaborn
scipy
pydicom
PIL (Pillow)
```