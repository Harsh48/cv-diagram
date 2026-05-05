# Diagram Understanding System — Technical Report

## 1. Problem Summary

The task requires building a pipeline that takes an architectural design diagram (PNG/JPG) and:

1. Detects all visual elements — text, bounding boxes, arrows, icons.
2. Associates elements spatially (which text/icon belongs to which box/region).
3. Infers directional relationships from arrows.
4. Produces an annotated image and a structured JSON graph.

---

## 2. Toolkit and Model Choices

### 2.1 Text Detection — Tesseract OCR (`pytesseract`)

**Choice:** Tesseract 5 with LSTM engine (OEM 3), sparse-text page-segmentation mode (PSM 11).

**Why PSM 11:** Architectural diagrams contain isolated multi-word labels at arbitrary positions — not flowing paragraphs. PSM 11 treats each word as independent, avoiding the layout assumptions of PSM 3 (auto) that can merge or skip tokens in low-density areas.

**Preprocessing:** The image is upscaled 2× with bicubic interpolation before OCR. Tesseract's internal DPI assumption means that text occupying a small pixel footprint (as is common in compact diagrams) is much more accurately decoded after upscaling. Adaptive thresholding (Gaussian, block size 31) normalises the varying background colours (blue/green regions) before the binarisation step.

**Alternatives considered:**
- *EasyOCR* (ResNet + LSTM): Higher accuracy on stylised or small fonts; better handles rotated text. Trade-off: ~10× slower and requires PyTorch.
- *PaddleOCR*: State-of-the-art on benchmark datasets; supports curved text. Trade-off: heavy dependency.
- *AWS Textract / Google Vision*: Excellent accuracy; zero local setup. Trade-off: network latency, cost, data privacy.

For offline, low-latency, dependency-light use, Tesseract is the pragmatic default.

---

### 2.2 Region Detection — OpenCV HSV Segmentation + Contour Analysis

**Choice:** Convert to HSV colour space; apply inRange thresholds for blue (H: 95–135) and green (H: 38–90) to isolate grouping regions. Morphological close+open removes noise. `findContours` with `RETR_EXTERNAL` extracts region outlines. A second pass with `RETR_TREE` on a lightness threshold finds white rectangular component boxes.

**Why HSV over RGB/BGR:** HSV separates hue (colour identity) from saturation and value (lighting), making the thresholds robust to minor brightness variation across a printed or screen-captured diagram. The blue AWS region and green on-prem/serverless regions are reliably isolated.

**Containment hierarchy:** After extracting all regions, a simple O(n²) containment check (each region's centroid tested against all others) assigns a `parent_id` to every region whose centroid falls inside a larger region. This reconstructs the hierarchical nesting (e.g., Search UI → Front-End → AWS group) without a deep-learning scene parser.

**Alternatives considered:**
- *Segment Anything Model (SAM)*: Zero-shot semantic segmentation; would handle arbitrary shapes. Trade-off: GPU required, significant latency, overkill for solid-coloured rectangles.
- *Mask R-CNN / Detectron2*: Requires a labelled diagram dataset to fine-tune. Trade-off: no public "diagram region" weights exist.

---

### 2.3 Arrow / Connection Detection — Canny + HoughLinesP

**Choice:** Gaussian blur → Canny edge detection (thresholds 30/100) → probabilistic Hough line transform (`HoughLinesP`, minLineLength=45, maxLineGap=25). A greedy deduplication pass retains only the longest non-overlapping segments.

Arrow endpoints are matched to the nearest region centroid (within 100 px) to determine source and target nodes. Arrowheads are drawn on the annotated image by computing a normalised direction vector and offsetting two flank points.

**Why probabilistic Hough over standard Hough:** `HoughLinesP` returns finite line *segments* with explicit start/end points, which is exactly what is needed to determine connection endpoints. Standard `HoughLines` returns infinite lines — reconstructing endpoints requires additional work.

**Limitations:** Dashed lines (used for boundary arrows in many AWS diagrams) are recovered by the `maxLineGap=25` parameter that bridges short gaps. Very curved connectors (bezier arcs) are only partially detected; the midpoint and direction will be approximate.

**Alternatives:**
- *Deep-learning line detector (LETR, HAWP)*: Handles curves and broken lines better. Trade-off: requires model weights and GPU.
- *Skeleton-based tracing*: Erode lines to 1-pixel width, then trace connected components. More accurate for complex paths but slower and sensitive to text pixels overlapping lines.

---

### 2.4 Graph Representation — NetworkX `DiGraph`

A directed graph (`nx.DiGraph`) stores two edge types:

| Edge type | Meaning |
|---|---|
| `contains` | Structural parent→child containment |
| `connects` | Directional arrow from one entity to another |

Labels on edges (e.g., `-VPN`) are attached by finding OCR tokens whose centre is within 55 px of the arrow midpoint.

The graph is exported as JSON (`diagram_graph.json`) and visualised with a spring-layout NetworkX render (`diagram_graph_visual.png`).

---

## 3. End-to-End Pipeline

```
Input PNG/JPG
     │
     ▼
[Preprocess]  Upscale 2×, adaptive threshold
     │
     ├─▶ [OCR]           Tesseract PSM 11 → TextElement list (text, bbox, confidence)
     │
     ├─▶ [Colour Seg.]   HSV mask → blue/green Region list
     │       └──▶ [Box Det.]  Lightness thresh → white Region list
     │       └──▶ [Hierarchy] Containment check → parent_id assignment
     │       └──▶ [Assoc.]    Token ↔ innermost region mapping
     │
     ├─▶ [Line Det.]     Canny → HoughLinesP → Arrow list (start, end, label)
     │
     ├─▶ [Graph Build]   Regions → nodes; arrows + containment → edges
     │
     └─▶ [Output]
             annotated_diagram.png   (bounding boxes + arrow overlays)
             diagram_graph.json      (structured graph)
             diagram_graph_visual.png (NetworkX spring layout)
```

---

## 4. Trade-offs and Alternative Approaches

| Concern | Current approach | Alternative |
|---|---|---|
| OCR quality on small text | Tesseract + 2× upscale | EasyOCR / PaddleOCR (better accuracy, heavier) |
| Region shape | Axis-aligned bounding rect | Polygon contours (more precise for rounded regions) |
| Arrow direction | Source = endpoint nearest to a region centroid | Deep-learning arrow-tip detector (handles overlapping arrows) |
| Icon detection | Not classified beyond region membership | CLIP zero-shot matching against icon library |
| Curved connectors | Partially captured by HoughLinesP gap bridging | Skeleton tracing or LETR |
| End-to-end approach | Multi-stage classical CV | Vision-language model (GPT-4V / Claude Vision) prompted to return JSON — higher accuracy, no CV code, but requires API access and is non-deterministic |

A vision-language model (VLM) approach is worth highlighting: prompting Claude or GPT-4V with the diagram image and a structured JSON schema request can achieve near-human accuracy on text extraction and relationship inference with zero custom CV code. The classical pipeline above remains preferable when reproducibility, offline operation, or white-box interpretability is required.

---

*Report length: ~1.5 pages. Implementation: `analyze.py` (~320 LOC). Dependencies: `opencv-python`, `pytesseract`, `Pillow`, `networkx`, `matplotlib`.*
