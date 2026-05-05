# Diagram Analyzer — CV Pipeline

Extracts logical structure from architectural design diagram images (PNG/JPG). Produces an annotated image, a structured JSON graph, and a visual graph render.

---

## Setup

```bash
# macOS (Tesseract)
brew install tesseract

# Python dependencies
pip install -r requirements.txt
```

**Dependencies:** `opencv-python`, `pytesseract`, `Pillow`, `networkx`, `matplotlib`

---

## Usage

```bash
python analyze.py path/to/diagram.png
# outputs to output/ by default

python analyze.py diagram.png --output results/
```

---

## Outputs

| File | Description |
|---|---|
| `annotated_diagram.png` | Original image with bounding-box and arrow overlays |
| `diagram_graph.json` | Structured JSON: nodes, edges, text tokens |
| `diagram_graph_visual.png` | NetworkX spring-layout graph render |

---

## Pipeline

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
     └─▶ [Output]        annotated_diagram.png, diagram_graph.json, diagram_graph_visual.png
```

---

## Architecture

### Text Detection — Tesseract OCR

Tesseract 5 with LSTM engine (OEM 3), sparse-text page-segmentation mode (PSM 11).

**PSM 11** treats each word as independent, avoiding the layout assumptions of PSM 3 (auto) that can merge or skip tokens in the low-density regions typical of architectural diagrams.

**Preprocessing:**
- 2× upscale with bicubic interpolation — small text on compact diagrams decodes more accurately after upscaling due to Tesseract's internal DPI assumption.
- Adaptive Gaussian thresholding (block size 31) normalises varying background colours (blue/green regions) before binarisation.

### Region Detection — OpenCV HSV Segmentation

Converts to HSV colour space and applies `inRange` thresholds:

| Region type | Hue range |
|---|---|
| Blue (AWS grouping) | H: 95–135 |
| Green (on-prem / serverless) | H: 38–90 |

Morphological close+open removes noise. `findContours` with `RETR_EXTERNAL` extracts region outlines. A second pass with `RETR_TREE` on a lightness threshold finds white rectangular component boxes.

**HSV over RGB/BGR:** HSV separates hue from saturation/value, making thresholds robust to minor brightness variation across printed or screen-captured diagrams.

**Containment hierarchy:** An O(n²) centroid-in-region check assigns each region a `parent_id`, reconstructing nested structure (e.g., Search UI → Front-End → AWS group) without a deep-learning scene parser.

### Arrow Detection — Canny + HoughLinesP

Gaussian blur → Canny edge detection (thresholds 30/100) → `HoughLinesP` (minLineLength=45, maxLineGap=25). A greedy deduplication pass retains only the longest non-overlapping segments.

Arrow endpoints are matched to the nearest region centroid within 100 px to determine source and target nodes. Edge labels (e.g., `-VPN`) are attached by finding OCR tokens whose centre is within 55 px of the arrow midpoint.

**Probabilistic vs standard Hough:** `HoughLinesP` returns finite segments with explicit start/end points. Standard `HoughLines` returns infinite lines, requiring additional endpoint reconstruction.

**Note on dashed lines:** The `maxLineGap=25` parameter bridges short gaps in dashed connectors. Curved bezier connectors are only partially detected; direction will be approximate.

### Graph Representation — NetworkX DiGraph

A directed graph (`nx.DiGraph`) stores two edge types:

| Edge type | Meaning |
|---|---|
| `contains` | Structural parent → child containment |
| `connects` | Directional arrow between entities |

---

## Limitations & Alternatives

| Concern | Current approach | Alternative |
|---|---|---|
| OCR quality on small text | Tesseract + 2× upscale | EasyOCR / PaddleOCR (better accuracy, heavier) |
| Region shape | Axis-aligned bounding rect | Polygon contours (more precise for rounded regions) |
| Arrow direction | Endpoint nearest region centroid | Deep-learning arrow-tip detector |
| Icon detection | Region membership only | CLIP zero-shot matching against an icon library |
| Curved connectors | HoughLinesP gap bridging | Skeleton tracing or LETR |
| End-to-end | Multi-stage classical CV | Vision-language model (GPT-4V / Claude Vision) prompted to return JSON |

A vision-language model (VLM) approach — prompting Claude or GPT-4V with the diagram and a structured JSON schema — can achieve near-human accuracy on text extraction and relationship inference with zero custom CV code. The classical pipeline is preferable when offline operation, reproducibility, or white-box interpretability is required.
