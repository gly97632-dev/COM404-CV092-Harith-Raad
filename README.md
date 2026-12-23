# CV-092 | Road-sign detection with colour segmentation and moments

**Student:** Harith Raad Fahad Fadhel Al-Rubaie  
**Course:** COM404 Computer Vision, Al-Farabi University

## Problem
Find four street sign/signal classes (traffic light, stop, speed limit and crosswalk) using traditional image processing and a feature-based classifier.

## Data
[Road Sign Detection by Andrew Maranhao (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection), 877 images with Pascal VOC bounding-box XML annotations. The dataset is split randomly by image (seed 92): 701 training, 176 held-out test images. No test annotations are used for training. The exact image lists are saved in results/split.json. Images are kept at their original resolution unless the maximum side exceeds 720 px; annotations are scaled accordingly.

## Method
1. Convert the BGR input to HSV and create six binary color masks (red, yellow, green, blue, white and dark regions), plus a combined bright-color mask. Apply 3 × 3 morphological closing.
2. Extract external contours and filter by bounding box area/aspect, moment-based filling ratio and elongation derived from second central moments. Expand plausible color blobs to support signs and vertical traffic lights.
3. Compute HOG descriptors from grayscale 48 × 48 candidate crops: 8 × 8 cells, 9 unsigned orientation bins, one-cell-stride 2 × 2 L2-Hys blocks, 900 features. Train a class-weighted linear SVM, C=0.1, with the four sign classes and a background class. Training crops include ground truth, mirrored crops, overlapping proposals and sampled negatives. Discard predictions classified as background or with a negative winning decision score. Apply class-agnostic NMS (IoU 0.4).
4. Match predictions to still-unmatched reference boxes in descending score order at IoU ≥ 0.5, irrespective of class; measure precision, recall and classification accuracy on matches. Class-aware precision/recall are also reported.

## Run
Python 3.10+ recommended. The supplied model allows a fast offline demonstration:

```bash
python -m pip install -r requirements.txt
python detect_signs.py --demo examples/street.jpg
```

A full labeled-data run:

```bash
python download_data.py
python detect_signs.py
python make_report.py
```

The dataset is about 219 MiB and is downloaded separately. The model and one held-out sample are bundled, along with actual numeric results. The provided model uses scikit-learn 1.8.0; for incompatible model environments, train it again using the full dataset.

## Results (176 held-out images)

| Metric | Value |
|---|---:|
| Reference boxes | 249 |
| Predicted boxes | 558 |
| True positive matches | 136 |
| False positives | 422 |
| False negatives | 113 |
| Detection precision (IoU ≥ 0.5) | 24.37% |
| Detection recall (IoU ≥ 0.5) | 54.62% |
| Classification accuracy on 136 matched signs | 99.26% (135/136) |
| Candidate recall before SVM/NMS | 65.86% |
| Class-aware precision | 24.19% |
| Class-aware recall | 54.22% |

The high matched-only classification score must not be confused with the quality of the full detector. Matched detections disproportionately include speed-limit signs (103 of 136 matches). 85 ground-truth signs have no candidate at IoU 0.5 even before classification; background false positives dominate the predictions. The detector is not reliable enough for real-world driving decisions.

![Failure examples: green ground truth, orange prediction](results/failure_examples.jpg)

![Successful examples](results/successful_examples.jpg)

Results:
- results/metrics.json: aggregate counts and scores.
- results/per_image.csv: 176 individual test-image rows with counts.
- results/split.json: exact split (all 877 original XML filenames).
- results/matched_class_confusion.csv: rows are true class, columns predicted class; order trafficlight, stop, speedlimit, crosswalk.
- models/hog_svm.joblib: trained model.
- report.pdf: two-page report with actual results and failure analysis.

## Limitations
Color segmentation is sensitive to illumination and reflections. Fixed aspect-ratio and shape rules may miss unusual or partially occluded objects. Small signs can lose details during resizing. Random image-level splitting does not guarantee capture-location independence. Classification accuracy is conditional on successful localization. No autonomous-driving safety claims are made.

## Sources and AI assistance
- Original dataset: [andrewmvd/road-sign-detection](https://www.kaggle.com/datasets/andrewmvd/road-sign-detection).
- N. Dalal and B. Triggs, Histograms of Oriented Gradients for Human Detection, CVPR 2005 (basis of HOG; implemented here directly).
- OpenCV, NumPy, scikit-learn, Matplotlib, joblib and ReportLab are used as libraries.
- ChatGPT assisted with designing and implementing the pipeline, running the actual evaluation, producing figures and composing the report. All results are computed from original test annotations.
