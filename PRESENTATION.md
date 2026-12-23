# Five-minute presentation | CV-092

1. Explain the objective: detect traffic lights, stop, speed-limit and crosswalk signs.
2. Describe the Kaggle dataset and image-level 701/176 split. XML bounding boxes give reference coordinates and categories.
3. Explain HSV segmentation, contours, shape moments and aspect ratio; HOG describes local gradient patterns and a linear SVM classifies them.
4. Run: `python detect_signs.py --demo examples/street.jpg`. Open demo_output.jpg and explain the prediction labels and boxes.
5. Open report.pdf and show precision/recall, classification accuracy among matched signs, and the failure images. Describe missing proposals versus classifier errors and disclose AI assistance.

## Practice questions
- Why use HSV? Hue and saturation are more directly related to color than RGB intensity, although lighting can still change them.
- What are moments? Weighted spatial sums that describe a region; second central moments quantify its spread and shape.
- What is HOG? Histograms of gradient orientations in local cells, normalized in overlapping blocks.
- What is IoU? The intersection area divided by the union area of two bounding boxes.
- Why is classification accuracy computed only for matched detections? A missed sign has no class prediction; recall reports that failure separately.
- Why use held-out test images? Evaluate generalization on data not used to fit the SVM.
- Why show failures? Classical color/shape methods are limited by shadows, tiny signs, clutter and occlusion.
