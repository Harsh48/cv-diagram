#!/usr/bin/env python3
import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw
import json
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict


@dataclass
class TextElement:
    text: str
    x: int; y: int; w: int; h: int
    confidence: float
    region_id: Optional[str] = None

    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


@dataclass
class Region:
    id: str
    label: str
    x: int; y: int; w: int; h: int
    color: str  # 'blue' | 'green' | 'white'
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)

    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def area(self) -> int:
        return self.w * self.h

    def contains_point(self, x: int, y: int) -> bool:
        return self.x <= x <= self.x + self.w and self.y <= y <= self.y + self.h


@dataclass
class Arrow:
    start: Tuple[int, int]
    end: Tuple[int, int]
    label: Optional[str] = None
    source_id: Optional[str] = None
    target_id: Optional[str] = None


class DiagramAnalyzer:
    def __init__(self, image_path: str, output_dir: str = "output"):
        self.image_path = image_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"Cannot load image: {image_path}")

        self.image_rgb = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        self.h, self.w = self.image.shape[:2]

        self.text_elements: List[TextElement] = []
        self.regions: List[Region] = []
        self.arrows: List[Arrow] = []
        self.graph = nx.DiGraph()
        self._region_counter = 0

    def detect_text(self):
        print("[1/5] Detecting text elements via OCR …")

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        scale = 2.0
        enlarged = cv2.resize(gray, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)
        thresh = cv2.adaptiveThreshold(
            enlarged, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 10)

        cfg = "--psm 11 --oem 3"
        data = pytesseract.image_to_data(thresh, output_type=pytesseract.Output.DICT,
                                          config=cfg)

        seen = set()
        for i in range(len(data["text"])):
            conf = int(data["conf"][i])
            text = data["text"][i].strip()
            if conf < 30 or not text:
                continue
            x = int(data["left"][i]  / scale)
            y = int(data["top"][i]   / scale)
            w = int(data["width"][i] / scale)
            h = int(data["height"][i]/ scale)
            key = (text, x, y)
            if key not in seen:
                seen.add(key)
                self.text_elements.append(
                    TextElement(text=text, x=x, y=y, w=w, h=h,
                                confidence=conf / 100.0))

        print(f"       {len(self.text_elements)} text tokens found")

    def detect_regions(self):
        print("[2/5] Detecting grouped regions …")

        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)

        colour_specs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {
            "blue":  [(np.array([95, 15, 160]), np.array([135, 90, 255]))],
            "green": [(np.array([38, 15, 150]), np.array([90,  90, 255]))],
        }

        for colour, ranges in colour_specs.items():
            mask = np.zeros((self.h, self.w), dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, lo, hi)

            k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
            for cnt in sorted(cnts, key=cv2.contourArea, reverse=True):
                if cv2.contourArea(cnt) < 8000:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                self._add_region(x, y, w, h, colour)

        self._detect_white_boxes()
        self.regions.sort(key=lambda r: r.area(), reverse=True)
        self._build_hierarchy()
        self._associate_text()

        print(f"       {len(self.regions)} regions found")

    def _add_region(self, x, y, w, h, colour) -> Region:
        rid = f"{colour}_{self._region_counter}"
        self._region_counter += 1
        r = Region(id=rid, label=f"{colour.capitalize()} region",
                   x=x, y=y, w=w, h=h, color=colour)
        self.regions.append(r)
        return r

    def _detect_white_boxes(self):
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 228, 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)

        cnts, _ = cv2.findContours(thresh, cv2.RETR_TREE,
                                    cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 1500 or area > 0.25 * self.h * self.w:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if not (4 <= len(approx) <= 8):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if any(self._iou((x, y, x+w, y+h), r.bbox()) > 0.45
                   for r in self.regions):
                continue
            self._add_region(x, y, w, h, "white")

    @staticmethod
    def _iou(b1, b2) -> float:
        xi1 = max(b1[0], b2[0]); yi1 = max(b1[1], b2[1])
        xi2 = min(b1[2], b2[2]); yi2 = min(b1[3], b2[3])
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
        a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
        union = a1 + a2 - inter
        return inter / union if union else 0.0

    def _build_hierarchy(self):
        for child in self.regions:
            cx, cy = child.center()
            best_parent = None
            best_area = float("inf")
            for parent in self.regions:
                if parent.id == child.id:
                    continue
                if (parent.contains_point(cx, cy)
                        and parent.area() > child.area()
                        and parent.area() < best_area):
                    best_area = parent.area()
                    best_parent = parent
            if best_parent:
                child.parent_id = best_parent.id
                if child.id not in best_parent.children:
                    best_parent.children.append(child.id)

    def _associate_text(self):
        for tok in self.text_elements:
            cx, cy = tok.center()
            best = None
            best_area = float("inf")
            for r in self.regions:
                if r.contains_point(cx, cy) and r.area() < best_area:
                    best_area = r.area()
                    best = r
            if best:
                tok.region_id = best.id
                if best.label.endswith("region"):
                    best.label = tok.text

    def detect_arrows(self):
        print("[3/5] Detecting arrows and connections …")

        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 30, 100)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

        raw = cv2.HoughLinesP(edges, 1, np.pi / 180,
                               threshold=25, minLineLength=45, maxLineGap=25)
        if raw is None:
            print("       no lines detected")
            return

        segments = [((int(l[0][0]), int(l[0][1])),
                     (int(l[0][2]), int(l[0][3]))) for l in raw]

        for start, end in self._merge_segments(segments):
            src = self._nearest_region(start)
            tgt = self._nearest_region(end)
            if src and tgt and src != tgt:
                self.arrows.append(Arrow(start=start, end=end,
                                         source_id=src, target_id=tgt))

        self._assign_arrow_labels()
        print(f"       {len(self.arrows)} connections found")

    def _merge_segments(self, segments: list) -> list:
        segments_by_length = sorted(
            segments,
            key=lambda s: np.hypot(s[1][0]-s[0][0], s[1][1]-s[0][1]),
            reverse=True)

        kept = []
        for seg in segments_by_length:
            (x1, y1), (x2, y2) = seg
            if np.hypot(x2-x1, y2-y1) < 50:
                continue
            dup = False
            for k in kept:
                d = min(self._pt_seg_dist(seg[0], k),
                        self._pt_seg_dist(seg[1], k))
                if d < 18:
                    dup = True
                    break
            if not dup:
                kept.append(seg)
        return kept

    @staticmethod
    def _pt_seg_dist(pt, seg) -> float:
        px, py = pt
        (x1, y1), (x2, y2) = seg
        dx, dy = x2 - x1, y2 - y1
        if dx == dy == 0:
            return np.hypot(px-x1, py-y1)
        t = max(0.0, min(1.0, ((px-x1)*dx + (py-y1)*dy) / (dx*dx + dy*dy)))
        return np.hypot(px - (x1 + t*dx), py - (y1 + t*dy))

    def _nearest_region(self, point, max_dist: int = 100) -> Optional[str]:
        px, py = point
        best = None
        best_d = max_dist
        for r in self.regions:
            cx, cy = r.center()
            d = np.hypot(cx - px, cy - py)
            if d < best_d:
                best_d = d
                best = r.id
        return best

    def _assign_arrow_labels(self):
        for arrow in self.arrows:
            mx = (arrow.start[0] + arrow.end[0]) // 2
            my = (arrow.start[1] + arrow.end[1]) // 2
            for tok in self.text_elements:
                if np.hypot(tok.center()[0]-mx, tok.center()[1]-my) < 55:
                    arrow.label = tok.text
                    break

    def build_graph(self):
        print("[4/5] Building entity graph …")

        for region in self.regions:
            tokens = [t.text for t in self.text_elements
                      if t.region_id == region.id]
            label = " ".join(tokens) if tokens else region.label

            self.graph.add_node(
                region.id,
                label=label.strip(),
                type="group" if region.color in ("blue", "green") else "component",
                color=region.color,
                bbox=[region.x, region.y, region.w, region.h],
                parent=region.parent_id,
            )

        for region in self.regions:
            if region.parent_id:
                self.graph.add_edge(region.parent_id, region.id,
                                    relationship="contains", label="")

        for arrow in self.arrows:
            if arrow.source_id and arrow.target_id:
                self.graph.add_edge(
                    arrow.source_id, arrow.target_id,
                    relationship="connects",
                    label=arrow.label or "",
                )

        print(f"       {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    def annotate_image(self) -> str:
        print("[5/5] Generating outputs …")

        pil = Image.fromarray(self.image_rgb.copy())
        draw = ImageDraw.Draw(pil)

        COLOURS = {
            "blue":  (30,  90, 220),
            "green": (20, 160,  70),
            "white": (210, 80,  10),
        }

        for r in self.regions:
            col = COLOURS.get(r.color, (120, 120, 120))
            lw = 3 if r.color in ("blue", "green") else 2
            draw.rectangle([r.x, r.y, r.x+r.w, r.y+r.h], outline=col, width=lw)
            draw.text((r.x + 4, r.y + 4),
                      f"[{r.color.upper()[0]}] {r.label[:28]}",
                      fill=col)

        for tok in self.text_elements:
            draw.rectangle(tok.bbox(), outline=(220, 30, 30), width=1)

        for arrow in self.arrows:
            draw.line([arrow.start, arrow.end], fill=(40, 40, 230), width=2)
            self._draw_arrowhead(draw, arrow.start, arrow.end)
            if arrow.label:
                mx = (arrow.start[0] + arrow.end[0]) // 2
                my = (arrow.start[1] + arrow.end[1]) // 2
                draw.text((mx, my - 10), arrow.label, fill=(40, 40, 230))

        path = str(self.output_dir / "annotated_diagram.png")
        pil.save(path)
        return path

    @staticmethod
    def _draw_arrowhead(draw, start, end, size: int = 12):
        dx, dy = end[0]-start[0], end[1]-start[1]
        length = np.hypot(dx, dy)
        if length == 0:
            return
        dx /= length; dy /= length
        p1 = (int(end[0] - size*dx + size//2*dy),
              int(end[1] - size*dy - size//2*dx))
        p2 = (int(end[0] - size*dx - size//2*dy),
              int(end[1] - size*dy + size//2*dx))
        draw.polygon([end, p1, p2], fill=(40, 40, 230))

    def export_json(self) -> dict:
        output = {
            "metadata": {
                "source_image": self.image_path,
                "dimensions": {"width": self.w, "height": self.h},
                "counts": {
                    "text_tokens": len(self.text_elements),
                    "regions": len(self.regions),
                    "connections": len(self.arrows),
                    "graph_nodes": self.graph.number_of_nodes(),
                    "graph_edges": self.graph.number_of_edges(),
                },
            },
            "nodes": [
                {
                    "id": nid,
                    "label": attrs.get("label", ""),
                    "type": attrs.get("type", ""),
                    "color": attrs.get("color", ""),
                    "bbox": attrs.get("bbox", []),
                    "parent_id": attrs.get("parent"),
                }
                for nid, attrs in self.graph.nodes(data=True)
            ],
            "edges": [
                {
                    "source": src,
                    "target": dst,
                    "relationship": attrs.get("relationship", ""),
                    "label": attrs.get("label", ""),
                }
                for src, dst, attrs in self.graph.edges(data=True)
            ],
            "text_elements": [
                {
                    "text": t.text,
                    "bbox": [t.x, t.y, t.w, t.h],
                    "confidence": round(t.confidence, 2),
                    "region_id": t.region_id,
                }
                for t in self.text_elements
            ],
        }

        path = self.output_dir / "diagram_graph.json"
        path.write_text(json.dumps(output, indent=2))
        return output

    def visualize_graph(self):
        if not self.graph.nodes:
            return

        fig, ax = plt.subplots(figsize=(16, 10))

        NODE_COLOURS = {
            "blue":  "#AED6F1",
            "green": "#A9DFBF",
            "white": "#FDEBD0",
        }
        node_fill = [NODE_COLOURS.get(
                         self.graph.nodes[n].get("color", "white"), "#DDDDDD")
                     for n in self.graph.nodes]

        labels = {}
        for n, attrs in self.graph.nodes(data=True):
            words = attrs.get("label", n).split()
            labels[n] = "\n".join(
                " ".join(words[i:i+3]) for i in range(0, len(words), 3))

        pos = nx.spring_layout(self.graph, k=2.8, seed=42)

        nx.draw_networkx_nodes(self.graph, pos, node_color=node_fill,
                               node_size=2200, ax=ax, alpha=0.92)
        nx.draw_networkx_labels(self.graph, pos, labels=labels,
                                font_size=8, ax=ax)

        conn_edges = [(u, v) for u, v, d in self.graph.edges(data=True)
                      if d.get("relationship") == "connects"]
        cont_edges = [(u, v) for u, v, d in self.graph.edges(data=True)
                      if d.get("relationship") == "contains"]

        nx.draw_networkx_edges(self.graph, pos, edgelist=conn_edges,
                               edge_color="#1A5276", arrows=True,
                               arrowsize=20, width=2, ax=ax,
                               connectionstyle="arc3,rad=0.12")
        nx.draw_networkx_edges(self.graph, pos, edgelist=cont_edges,
                               edge_color="#AAB7B8", arrows=True,
                               arrowsize=14, width=1,
                               style="dashed", ax=ax)

        edge_labels = {(u, v): d["label"]
                       for u, v, d in self.graph.edges(data=True)
                       if d.get("label")}
        if edge_labels:
            nx.draw_networkx_edge_labels(self.graph, pos,
                                          edge_labels=edge_labels,
                                          font_size=7, ax=ax)

        legend = [
            mpatches.Patch(color="#AED6F1", label="Cloud group (blue)"),
            mpatches.Patch(color="#A9DFBF", label="On-prem / serverless group (green)"),
            mpatches.Patch(color="#FDEBD0", label="Component box (white)"),
            plt.Line2D([0],[0], color="#1A5276", lw=2, label="Directional connection"),
            plt.Line2D([0],[0], color="#AAB7B8", lw=1, ls="--", label="Contains"),
        ]
        ax.legend(handles=legend, loc="upper left", fontsize=9)
        ax.set_title("Extracted Entity Graph", fontsize=14, fontweight="bold")
        ax.axis("off")

        path = str(self.output_dir / "diagram_graph_visual.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()

    def run(self) -> dict:
        banner = "=" * 62
        print(f"\n{banner}")
        print("  DIAGRAM ANALYZER  |  CV Pipeline")
        print(f"  Image : {self.image_path}  ({self.w}×{self.h})")
        print(f"{banner}\n")

        self.detect_text()
        self.detect_regions()
        self.detect_arrows()
        self.build_graph()

        self.annotate_image()
        graph_data = self.export_json()
        self.visualize_graph()

        print(f"\n{banner}")
        print("  RESULTS")
        print(f"  Text tokens  : {len(self.text_elements)}")
        print(f"  Regions      : {len(self.regions)}")
        print(f"  Connections  : {len(self.arrows)}")
        print(f"  Graph nodes  : {self.graph.number_of_nodes()}")
        print(f"  Graph edges  : {self.graph.number_of_edges()}")
        print(f"\n  Output → {self.output_dir}/")
        print(f"    annotated_diagram.png")
        print(f"    diagram_graph.json")
        print(f"    diagram_graph_visual.png")
        print(f"{banner}\n")

        return graph_data


def main():
    ap = argparse.ArgumentParser(
        description="Extract logical structure from design diagram images.")
    ap.add_argument("image", help="Path to diagram PNG/JPG")
    ap.add_argument("--output", default="output",
                    help="Directory for output files (default: output/)")
    args = ap.parse_args()

    DiagramAnalyzer(args.image, args.output).run()


if __name__ == "__main__":
    main()
