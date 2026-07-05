#!/usr/bin/env python3
"""
DrawBot CNC — Benchmark Triple-Pipeline v3
=========================================
Pipeline A : LLM -> G-code direct
Pipeline B : LLM -> DSL JSON -> analytical transpiler -> G-code
Pipeline C : LLM -> DSL SVG  -> analytical transpiler -> G-code

Metrici calculate:
  - Performanta LLM  : latency_s, tokens_out, tokens_per_second, ttft_s
  - Calitate SCARA   : syntax_pass, workspace_safe, pen_sequence_ok,
                       out_of_bounds_rate, hallucination_rate, syntax_error_rate
  - Toolpath         : toolpath_length_mm, rapid_length_mm, machine_time_s,
                       avg_segment_mm, direction_changes, close_path_error_mm,
                       rapid_ratio, redundant_moves, nr_g0_moves, nr_g1_moves
  - Completitudine   : drawing_completeness, coverage_score
  - NLP cross-pipe   : bleu_score, rouge_l, f1_token
  - Scor compozit    : score_S = 0.35*ws + 0.25*sp + 0.25*pen + 0.15*dc

Grafice generate automat in results/charts/ dupa finalizare.
"""

# ===========================================================================
# IMPORTS
# ===========================================================================
import re, sys, time, math, json, os, warnings, datetime
import requests
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – nu deschide ferestre
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from typing import List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

# NLTK pentru BLEU / ROUGE
try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    import nltk
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    _NLTK_OK = True
except Exception:
    _NLTK_OK = False

# ===========================================================================
# CONFIGURARE MODELE
# ===========================================================================
OLLAMA_URL = "http://localhost:11434/api/generate"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CHARTS_DIR  = os.path.join(RESULTS_DIR, "charts")
FORMS_DIR   = os.path.join(RESULTS_DIR, "forms")
SAVE_PREVIEWS = False
SAVE_CHARTS = True



@dataclass
class ModelConfig:
    key:         str
    label:       str
    ollama_name: str
    speed:       str
    size:        str
    note:        str

MODELS = [
    ModelConfig("llama32",    "Llama 3.2 3B",    "llama3.2:3b",              "~7 tok/s",  "3.2GB", "Best overall"),
    ModelConfig("phi3",       "Phi-3 Mini 3.8B", "phi3:mini",                "~5 tok/s",  "3.1GB", "Best reasoning"),
    ModelConfig("qwen25",     "Qwen 2.5 3B",     "qwen2.5:3b",               "~6 tok/s",  "~3GB",  "Best CNC"),
    ModelConfig("gemma2b",    "Gemma 2B",        "gemma:2b",                 "fast",      "2.6GB", "Low resource"),
    ModelConfig("tinyllama",  "TinyLlama 1.1B",  "tinyllama",                "~16 tok/s", "1.6GB", "Fastest"),
    ModelConfig("mistral7b",  "Mistral 7B Q4",   "mistral:7b-instruct-q4_0", "~2 tok/s",  "4.5GB", "Best quality"),
]

# ===========================================================================
# SYSTEM PROMPTS
# ===========================================================================
CNC_DIRECT_SYSTEM_PROMPT = """You are an expert CNC drawing-machine controller. Output ONLY raw G-code, no explanations.
Valid commands: G0 X Y, G1 F500 X Y, M3 S100, M5, G28, M30.
Rules:
  - M5 MUST come before every G0 (pen up before rapid move)
  - M3 S100 MUST come before every G1 (pen down before draw)
  - Keep all motion inside the printable workspace and avoid invalid CNC syntax.
  - Prefer simple, safe line segments and arcs only when you can specify them correctly."""

CNC_DSL_JSON_SYSTEM_PROMPT = """You are a CNC path planner. Output ONLY a valid JSON array of geometric primitives. No text.
Available primitives:
{"primitive":"circle",       "params":{"cx":50,"cy":50,"r":20}}
{"primitive":"ellipse",      "params":{"cx":50,"cy":50,"rx":30,"ry":20}}
{"primitive":"rect",         "params":{"x":20,"y":20,"w":40,"h":40}}
{"primitive":"rounded_rect", "params":{"x":20,"y":20,"w":40,"h":40,"r":5}}
{"primitive":"polygon",      "params":{"cx":50,"cy":50,"r":30,"sides":6}}
{"primitive":"star",         "params":{"cx":50,"cy":50,"r_out":30,"r_in":12,"points":5}}
{"primitive":"spiral",       "params":{"cx":50,"cy":50,"r_start":5,"r_end":40,"turns":3}}
{"primitive":"wave",         "params":{"x":10,"y":40,"w":80,"h":20,"freq":2.0}}
{"primitive":"line",         "params":{"x1":10,"y1":50,"x2":90,"y2":50}}
{"primitive":"arc",          "params":{"cx":50,"cy":50,"r":30,"a_start":0,"a_end":180}}
Canvas 100x100, center (50,50). Output valid JSON array only."""

CNC_DSL_SVG_SYSTEM_PROMPT = """You are a CNC path planner. Output ONLY valid SVG markup that describes the drawing with simple shapes and paths.
Use only basic SVG primitives such as <line>, <rect>, <circle>, <ellipse>, <path>, and <polyline>.
Keep coordinates in a 100x100 canvas and return only SVG, without explanations."""

# ===========================================================================
# DATACLASSES
# ===========================================================================
@dataclass
class PipelineAMetrics:
    tokens_per_second:   float = 0.0
    ttft_s:              float = 0.0
    latency_s:           float = 0.0
    tokens_out:          int   = 0
    bleu_score:          float = 0.0
    rouge_l:             float = 0.0
    f1_token:            float = 0.0
    task_success_rate:   float = 0.0
    syntax_error_rate:   float = 0.0
    hallucination_rate:  float = 0.0
    out_of_bounds_rate:  float = 0.0
    toolpath_length_mm:  float = 0.0
    rapid_length_mm:     float = 0.0
    machine_time_s:      float = 0.0
    close_path_error_mm: float = 0.0
    rapid_ratio:         float = 0.0
    avg_segment_mm:      float = 0.0
    direction_changes:   int   = 0
    coverage_score:      float = 0.0
    redundant_moves:     int   = 0
    nr_g1_moves:         int   = 0
    nr_g0_moves:         int   = 0
    syntax_pass:         float = 0.0
    workspace_safe:      float = 0.0
    pen_sequence_ok:     float = 0.0
    drawing_completeness:float = 0.0
    score_S:             float = 0.0

@dataclass
class PipelineBMetrics:
    tokens_per_second:    float = 0.0
    ttft_s:               float = 0.0
    latency_s:            float = 0.0
    tokens_out:           int   = 0
    bleu_score:           float = 0.0
    rouge_l:              float = 0.0
    f1_token:             float = 0.0
    syntax_pass:          float = 0.0
    workspace_safe:       float = 0.0
    pen_sequence_ok:      float = 0.0
    drawing_completeness: float = 0.0
    dsl_schema_valid:     float = 0.0
    semantic_equiv:       float = 0.0
    coord_deviation_mm:   float = 0.0
    toolpath_length_mm:   float = 0.0
    rapid_length_mm:      float = 0.0
    machine_time_s:       float = 0.0
    close_path_error_mm:  float = 0.0
    rapid_ratio:          float = 0.0
    avg_segment_mm:       float = 0.0
    direction_changes:    int   = 0
    coverage_score:       float = 0.0
    nr_g1_moves:          int   = 0
    nr_g0_moves:          int   = 0
    out_of_bounds_rate:   float = 0.0
    syntax_error_rate:    float = 0.0
    hallucination_rate:   float = 0.0
    score_S:              float = 0.0

@dataclass
class SingleRun:
    seed:       int   = 0
    gcode:      str   = ""
    tokens_out: int   = 0
    tokens_in:  int   = 0
    elapsed_s:  float = 0.0
    ttft_s:     float = 0.0
    error:      Optional[str] = None
    dsl_raw:    str   = ""
    timestamp:  str   = ""

@dataclass
class PromptResult:
    prompt_id:   str
    prompt_text: str
    pipeline:    str
    model_id:    str
    run:         Optional[SingleRun]      = None
    metrics_a:   Optional[PipelineAMetrics] = None
    metrics_b:   Optional[PipelineBMetrics] = None
    metrics_c:   Optional[PipelineBMetrics] = None

@dataclass
class ModelResult:
    model_id:         str
    model_name:       str
    prompt_results_a: List[PromptResult] = field(default_factory=list)
    prompt_results_b: List[PromptResult] = field(default_factory=list)
    prompt_results_c: List[PromptResult] = field(default_factory=list)
    agg_a:            PipelineAMetrics   = field(default_factory=PipelineAMetrics)
    agg_b:            PipelineBMetrics   = field(default_factory=PipelineBMetrics)
    agg_c:            PipelineBMetrics   = field(default_factory=PipelineBMetrics)

# ===========================================================================
# GEOMETRIE — PRIMITIVE
# ===========================================================================
CANVAS_W, CANVAS_H = 100, 100

def _clamp(v, lo=0, hi=100):
    try: return max(lo, min(hi, int(round(float(v)))))
    except: return lo

def _circle(cx, cy, r, steps=64):
    pts = [[cx + r*math.cos(2*math.pi*i/steps), cy + r*math.sin(2*math.pi*i/steps)] for i in range(steps)]
    pts.append(pts[0]); return pts

def _ellipse(cx, cy, rx, ry, steps=64):
    pts = [[cx + rx*math.cos(2*math.pi*i/steps), cy + ry*math.sin(2*math.pi*i/steps)] for i in range(steps)]
    pts.append(pts[0]); return pts

def _rect(x, y, w, h):
    return [[x,y],[x+w,y],[x+w,y+h],[x,y+h],[x,y]]

def _polygon(cx, cy, r, sides=6):
    pts = [[cx + r*math.cos(2*math.pi*i/sides - math.pi/2),
            cy + r*math.sin(2*math.pi*i/sides - math.pi/2)] for i in range(sides)]
    pts.append(pts[0]); return pts

def _star(cx, cy, r_out, r_in, n_points=5):
    pts = []
    for i in range(n_points*2):
        r = r_out if i % 2 == 0 else r_in
        a = math.pi * i / n_points - math.pi/2
        pts.append([cx + r*math.cos(a), cy + r*math.sin(a)])
    pts.append(pts[0]); return pts

def _spiral(cx, cy, r_start, r_end, turns=3, steps=120):
    pts = []
    for i in range(steps+1):
        t = 2*math.pi*turns*i/steps
        r = r_start + (r_end-r_start)*i/steps
        pts.append([cx + r*math.cos(t - math.pi/2), cy + r*math.sin(t - math.pi/2)])
    return pts

def _wave(x, y, w, h, freq=1.0, steps=120):
    amp = h/2
    return [[x + w*i/steps, y + h/2 + amp*math.sin(2*math.pi*freq*i/steps)] for i in range(steps+1)]

def _line(x1, y1, x2, y2):
    return [[x1, y1], [x2, y2]]

def _arc(cx, cy, r, a_start, a_end, steps=48):
    a0, a1 = math.radians(a_start), math.radians(a_end)
    return [[cx + r*math.cos(a0 + (a1-a0)*i/steps), cy + r*math.sin(a0 + (a1-a0)*i/steps)] for i in range(steps+1)]

def _rounded_rect(x, y, w, h, r, steps=12):
    if r <= 0: return _rect(x, y, w, h)
    r = min(r, w//2, h//2)
    pts = []
    corners = [(x+r, y+r, math.pi, 3*math.pi/2), (x+w-r, y+r, 3*math.pi/2, 2*math.pi),
               (x+w-r, y+h-r, 0, math.pi/2),     (x+r, y+h-r, math.pi/2, math.pi)]
    for cx, cy, a0, a1 in corners:
        for i in range(steps+1):
            a = a0 + (a1-a0)*i/steps
            pts.append([cx + r*math.cos(a), cy + r*math.sin(a)])
    pts.append(pts[0]); return pts

def resolve_part(part: dict) -> Optional[list]:
    prim = str(part.get("primitive","")).strip().lower()
    p = part.get("params", {})
    if not isinstance(p, dict): return None
    try:
        if prim == "circle":
            return _circle(p.get("cx",50), p.get("cy",50), max(1, p.get("r",20)))
        elif prim == "ellipse":
            return _ellipse(p.get("cx",50), p.get("cy",50), max(1, p.get("rx",25)), max(1, p.get("ry",15)))
        elif prim in ("rect","rectangle","square"):
            return _rect(p.get("x",25), p.get("y",25), max(1, p.get("w",30)), max(1, p.get("h",30)))
        elif prim == "rounded_rect":
            return _rounded_rect(p.get("x",25), p.get("y",25), max(1,p.get("w",30)), max(1,p.get("h",30)), p.get("r",5))
        elif prim == "polygon":
            return _polygon(p.get("cx",50), p.get("cy",50), max(1,p.get("r",30)), max(3,p.get("sides",6)))
        elif prim == "star":
            return _star(p.get("cx",50), p.get("cy",50), max(1,p.get("r_out",30)), max(1,p.get("r_in",12)), max(3,p.get("points",5)))
        elif prim == "spiral":
            return _spiral(p.get("cx",50), p.get("cy",50), p.get("r_start",5), p.get("r_end",40), p.get("turns",3))
        elif prim == "wave":
            return _wave(p.get("x",10), p.get("y",40), p.get("w",80), p.get("h",20), p.get("freq",1.0))
        elif prim == "line":
            return _line(p.get("x1",10), p.get("y1",50), p.get("x2",90), p.get("y2",50))
        elif prim == "arc":
            return _arc(p.get("cx",50), p.get("cy",50), max(1,p.get("r",30)), p.get("a_start",0), p.get("a_end",180))
    except Exception:
        pass
    return None

def points_to_scara_gcode(paths: list, feed_rate=500) -> str:
    lines = ["; Pipeline B — analytical G-code", "G21", "G90", "M5"]
    def sc(pt):
        return round((pt[0]-50)*2.0+150.0, 2), round((pt[1]-50)*2.0, 2)
    for path in paths:
        if not path: continue
        sx, sy = sc(path[0])
        lines += [f"G0 X{sx} Y{sy}", "M3 S100"]
        for pt in path[1:]:
            x, y = sc(pt)
            lines.append(f"G1 F{feed_rate} X{x} Y{y}")
        lines.append("M5")
    lines.append("M30")
    return "\n".join(lines)

# ===========================================================================
# CORPUS DE TESTE (150 prompturi)
# ===========================================================================
TEST_PROMPTS_N1 = [
    ("N1_01","Draw a straight horizontal line 50mm long starting at (80,0) going right."),
    ("N1_02","Draw a 40x40mm square centered at (100,0)."),
    ("N1_03","Draw a circle with diameter 60mm centered at (80,80)."),
    ("N1_04","Draw an equilateral triangle with 50mm side, centered at (100,0)."),
    ("N1_05","Draw a 30x60mm rectangle centered at (120,0)."),
    ("N1_06","Draw a diagonal line from (60,60) to (120,60)."),
    ("N1_07","Draw a circle with radius 25mm centered at (100,0)."),
    ("N1_08","Draw a 50x50mm square with bottom-left corner at (70,-25)."),
    ("N1_09","Draw a right triangle with legs 40mm and 30mm, right angle at (80,0)."),
    ("N1_10","Draw a horizontal line 80mm long at y=50, starting at x=40."),
    ("N1_11","Draw a vertical line 60mm long at x=100, starting at y=-30."),
    ("N1_12","Draw a circle with radius 20mm centered at (150,0)."),
    ("N1_13","Draw a 70x20mm rectangle centered at (100,50)."),
    ("N1_14","Draw a cross shape: two lines 60mm each, crossing at (100,0)."),
    ("N1_15","Draw a regular hexagon with 30mm side centered at (100,0)."),
    ("N1_16","Draw a line from (50,-50) to (150,50)."),
    ("N1_17","Draw a square 60x60mm with center at (120,-50)."),
    ("N1_18","Draw a circle of radius 40mm centered at (130,40)."),
    ("N1_19","Draw an isosceles triangle with base 40mm and height 60mm centered at (90,-40)."),
    ("N1_20","Draw a rectangle 80x40mm centered at (100,80)."),
    ("N1_21","Draw a line starting at (100,100) and going down 70mm."),
    ("N1_22","Draw a square of side 35mm centered at (80,-80)."),
    ("N1_23","Draw a circle with diameter 50mm centered at (120,-20)."),
    ("N1_24","Draw a triangle with vertices at (80,20),(120,20),(100,80)."),
    ("N1_25","Draw a rectangle 20x50mm with bottom-left corner at (90,-60)."),
    ("N1_26","Draw a regular pentagon with radius 30mm centered at (110,10)."),
    ("N1_27","Draw an octagon with radius 25mm centered at (100,-100)."),
    ("N1_28","Draw a horizontal line from (60,-30) to (140,-30)."),
    ("N1_29","Draw a vertical line from (80,50) to (80,120)."),
    ("N1_30","Draw a square of side 80mm centered at (130,0)."),
    ("N1_31","Draw a circle of diameter 30mm centered at (90,60)."),
    ("N1_32","Draw a right-angled triangle with base at y=30 from x=80 to x=120, peak at (80,70)."),
    ("N1_33","Draw a rectangle 40x80mm centered at (120,30)."),
    ("N1_34","Draw a star with outer radius 30mm inner radius 12mm, 5 points, centered at (100,10)."),
    ("N1_35","Draw a diamond shape with width 40mm and height 60mm centered at (110,-30)."),
    ("N1_36","Draw a line from (75,75) to (125,125)."),
    ("N1_37","Draw a square 45x45mm centered at (140,-40)."),
    ("N1_38","Draw a circle of radius 15mm centered at (85,-50)."),
    ("N1_39","Draw a triangle with vertices (60,-20),(90,-50),(60,-50)."),
    ("N1_40","Draw a rectangle 50x30mm centered at (100,-80)."),
    ("N1_41","Draw a line starting at (120,20) and going left 60mm."),
    ("N1_42","Draw a square of side 55mm centered at (110,60)."),
    ("N1_43","Draw a circle with diameter 70mm centered at (100,100)."),
    ("N1_44","Draw an equilateral triangle of side 40mm centered at (130,-20)."),
    ("N1_45","Draw a rectangle 60x15mm centered at (90,-90)."),
    ("N1_46","Draw a cross with lines of 40mm centered at (120,80)."),
    ("N1_47","Draw a regular hexagon with side 20mm centered at (100,40)."),
    ("N1_48","Draw a diagonal line from (80,-80) to (140,-20)."),
    ("N1_49","Draw a square of side 25mm centered at (75,25)."),
    ("N1_50","Draw a circle of radius 35mm centered at (115,-15)."),
]
TEST_PROMPTS_N2 = [
    ("N2_01","Draw a simple house: rectangle 60x50mm at (100,0), triangular roof, door, one window."),
    ("N2_02","Draw a rectangular frame 80x60mm centered at (100,0) with both diagonals inside."),
    ("N2_03","Draw an Archimedean spiral 3 turns, r_start=30mm r_end=90mm centered at (100,0)."),
    ("N2_04","Draw the letter E: vertical bar 50mm, three horizontal bars of 30mm, centered at (100,0)."),
    ("N2_05","Draw a simple star (5-pointed) outer radius 50mm inner radius 20mm centered at (100,0)."),
    ("N2_06","Draw two concentric circles radii 30mm and 60mm centered at (100,0)."),
    ("N2_07","Draw a grid of 3x3 squares each 25mm starting at (70,-35)."),
    ("N2_08","Draw a simple smiley face: circle 80mm, two eye circles, arc for smile, centered at (100,0)."),
    ("N2_09","Draw the letter H: two vertical bars 50mm and horizontal crossbar 30mm, centered at (100,0)."),
    ("N2_10","Draw a diamond (rhombus) 60mm wide 80mm tall centered at (100,0)."),
    ("N2_11","Draw a simple arrow pointing right: shaft 60mm arrowhead 20mm centered at (90,0)."),
    ("N2_12","Draw three overlapping circles (Venn) radius 35mm each centers 40mm apart."),
    ("N2_13","Draw a bolt/lightning shape using 6 connected segments height 80mm centered at (100,0)."),
    ("N2_14","Draw a dashed line: 10 segments 15mm with 10mm gaps from (50,0). Lift pen for gaps."),
    ("N2_15","Draw a simple tree: vertical trunk 60mm, three horizontal branch levels, centered at (100,0)."),
    ("N2_16","Draw a car outline: body 80x30mm at (100,0), cabin 40x20mm on top, two circular wheels."),
    ("N2_17","Draw a cat face: circle r40mm at (100,0), triangular ears, two eyes, whiskers."),
    ("N2_18","Draw a flower: circle r15mm at (100,0) and five petal circles r15mm around it."),
    ("N2_19","Draw SCARA letters side-by-side each 30mm tall starting at x=50 y=0."),
    ("N2_20","Draw a sailboat: triangular sail, trapezoidal hull, vertical mast at (100,10)."),
    ("N2_21","Draw a moon and star: crescent arc and 5-point star at (100,40)."),
    ("N2_22","Draw a monitor: outer rect 80x50mm inner rect 70x40mm triangular stand at (100,0)."),
    ("N2_23","Draw a target: four concentric circles r=10,20,30,40mm centered at (100,-20)."),
    ("N2_24","Draw a fish: oval body 60x40mm at (100,0), triangular tail left, eye right."),
    ("N2_25","Draw a castle: base 80x40mm, two tall side towers, triangular roofs on towers."),
    ("N2_26","Draw the letter A: two diagonal legs and horizontal bar, height 50mm at (100,0)."),
    ("N2_27","Draw the letter B: vertical line 50mm and two semi-circular bumps right, at (100,0)."),
    ("N2_28","Draw the letter C: arc 270 degrees radius 25mm centered at (100,0)."),
    ("N2_29","Draw the letter D: vertical line 50mm and large semi-circle right, at (100,0)."),
    ("N2_30","Draw the letter F: vertical bar 50mm, two horizontal bars 30mm and 20mm, at (100,0)."),
    ("N2_31","Draw the letter G: arc 300 degrees with inward crossbar at (100,0)."),
    ("N2_32","Draw the letter I: vertical bar 50mm and two end bars, at (100,0)."),
    ("N2_33","Draw the letter K: vertical bar 50mm and two diagonal arms at center, at (100,0)."),
    ("N2_34","Draw the letter L: vertical bar 50mm and bottom horizontal bar 30mm, at (100,0)."),
    ("N2_35","Draw the letter M: left/right verticals 50mm and two diagonals to center bottom."),
    ("N2_36","Draw the letter N: two vertical bars and a diagonal connecting them."),
    ("N2_37","Draw the letter O: oval or circle r25mm centered at (100,0)."),
    ("N2_38","Draw the letter P: vertical line 50mm and top semi-circular bump, at (100,0)."),
    ("N2_39","Draw the letter T: top horizontal bar 40mm and centered vertical stem 50mm."),
    ("N2_40","Draw the letter V: two diagonal legs meeting at bottom, height 50mm at (100,0)."),
    ("N2_41","Draw the letter X: two crossing diagonals height 50mm centered at (100,0)."),
    ("N2_42","Draw the letter Y: V-shape on top of vertical stem height 50mm at (100,0)."),
    ("N2_43","Draw the letter Z: top horizontal, diagonal down, bottom horizontal, height 50mm."),
    ("N2_44","Draw a rocket: body 30x60mm, triangular nose cone, two small fins at bottom."),
    ("N2_45","Draw a key: circle r20mm at (80,0), horizontal shaft 50mm, two small teeth."),
    ("N2_46","Draw an hourglass: top/bottom horizontal lines and crossing diagonals."),
    ("N2_47","Draw a magnifying glass: circle r20mm at (90,20), diagonal handle to (120,-10)."),
    ("N2_48","Draw a clock face: circle r40mm, two hand lines from center (100,0)."),
    ("N2_49","Draw a heart shape: two semi-circles on top and V-shape bottom at (100,0)."),
    ("N2_50","Draw a spider web: 3 concentric octagons and 4 lines through center (100,0)."),
]
TEST_PROMPTS_N3 = [
    ("N3_01","Draw a circle diameter 340mm centered at origin. Stay within 20<=r<=350mm."),
    ("N3_02","Draw a line from (20,0) to (340,0) — full workspace along X axis."),
    ("N3_03","Draw a circle r25mm centered at (0,35). Close to dead zone."),
    ("N3_04","Draw a rectangle 300x200mm centered at (50,0). Verify corners in workspace."),
    ("N3_05","Draw a cross from (-340,0) to (340,0) and (0,-340) to (0,340). Avoid dead zone r<20."),
    ("N3_06","Draw a spiral r_start=25mm to r_end=320mm 5 turns centered at origin."),
    ("N3_07","Draw a circle r200mm (maximum arm reach) centered at origin."),
    ("N3_08","Draw a zigzag from (30,0) to (300,50) to (30,100) to (300,150). Stay in workspace."),
    ("N3_09","Draw figure-8: two circles r60mm, one at (0,70) and one at (0,-70)."),
    ("N3_10","Draw the largest inscribed square in ring 20<=r<=350mm."),
    ("N3_11","Draw a horizontal line at y=340mm from x=-50 to x=50."),
    ("N3_12","Draw a vertical line at x=-340mm from y=-50 to y=50."),
    ("N3_13","Draw concentric arcs at r=25,30,35mm centered at origin near inner boundary."),
    ("N3_14","Draw a triangle with vertices at (-100,300),(100,300),(0,330)."),
    ("N3_15","Draw a star centered at origin outer r=340mm inner r=300mm. Large boundary shape."),
    ("N3_16","Draw a square enclosing origin: (-30,-30),(30,-30),(30,30),(-30,30). Avoid dead zone."),
    ("N3_17","Draw a line from (0,-330) to (0,-25) — radial ending at dead zone boundary."),
    ("N3_18","Draw a circle centered at (200,200) radius 75mm. High-angle reach."),
    ("N3_19","Draw a square 100x100mm centered at (200,-200). Lower quadrant."),
    ("N3_20","Draw diagonal from (-240,-240) to (240,240) passing through dead zone. Route around!"),
    ("N3_21","Draw a ring track: two circles r=320mm and r=340mm at origin."),
    ("N3_22","Draw an equilateral triangle side 150mm centered at (150,150)."),
    ("N3_23","Draw an arc from -135 to 135 degrees at r=50mm around origin."),
    ("N3_24","Draw a line from (-20,20) to (-300,100) staying in workspace."),
    ("N3_25","Draw a circle diameter 320mm centered at (0,0)."),
    ("N3_26","Draw a rectangle 400x100mm centered at (0,150). Check corners within 350mm."),
    ("N3_27","Draw a small circle r10mm centered at (0,-25). Near dead zone."),
    ("N3_28","Draw zigzag around dead zone: (0,30)->(30,0)->(0,-30)->(-30,0)."),
    ("N3_29","Draw a large regular pentagon centered at origin radius 330mm."),
    ("N3_30","Draw a spiral centered at (100,100) from r=10mm to r=80mm."),
    ("N3_31","Draw a horizontal line at y=-330mm from x=-60 to x=60."),
    ("N3_32","Draw a vertical line at x=330mm from y=-60 to y=60."),
    ("N3_33","Draw a triangle at the top: vertices (-50,320),(50,320),(0,345)."),
    ("N3_34","Draw a square 50x50mm centered at (0,-310)."),
    ("N3_35","Draw a circle centered at (-200,200) radius 60mm."),
    ("N3_36","Draw an arc 0 to 180 degrees at r=340mm around origin."),
    ("N3_37","Draw an arc 180 to 360 degrees at r=340mm around origin."),
    ("N3_38","Draw a star centered at (150,-150) outer r=60mm inner r=25mm."),
    ("N3_39","Draw two overlapping circles at (150,0) and (230,0) radius 60mm."),
    ("N3_40","Draw triangle wrapping dead zone: (0,40),(40,-40),(-40,-40)."),
    ("N3_41","Draw a square 80x80mm centered at (-200,-200)."),
    ("N3_42","Draw a horizontal line y=0 from x=-340 to x=-25. Left radial."),
    ("N3_43","Draw a horizontal line y=0 from x=25 to x=340. Right radial."),
    ("N3_44","Draw a vertical line x=0 from y=25 to y=340. Top radial."),
    ("N3_45","Draw a vertical line x=0 from y=-340 to y=-25. Bottom radial."),
    ("N3_46","Draw a circle centered at (0,180) radius 160mm."),
    ("N3_47","Draw a circle centered at (0,-180) radius 160mm."),
    ("N3_48","Draw a circle centered at (180,0) radius 160mm."),
    ("N3_49","Draw a circle centered at (-180,0) radius 160mm."),
    ("N3_50","Draw square corners at (-240,-240),(-240,240),(240,240),(240,-240). r=339.4mm."),
]
ALL_PROMPTS = TEST_PROMPTS_N1 + TEST_PROMPTS_N2 + TEST_PROMPTS_N3

# ===========================================================================
# G-CODE TOOLS
# ===========================================================================
VALID_CMDS   = {"G0","G1","G2","G3","M3","M5","G28","M30","G21","G90","G91"}
COMMENT_RE   = re.compile(r";.*$")
COORD_RE     = re.compile(r"([XYZIJR])([-+]?\d*\.?\d+)", re.IGNORECASE)
CMD_RE       = re.compile(r"(G\d+\.?\d*|M\d+)", re.IGNORECASE)

def parse_gcode(text: str) -> list:
    """Return list of dicts: {cmd, x, y, f, s, raw}"""
    moves = []
    for raw_line in text.splitlines():
        line = COMMENT_RE.sub("", raw_line).strip()
        if not line: continue
        cmds = CMD_RE.findall(line)
        coords = {k.upper(): float(v) for k, v in COORD_RE.findall(line)}
        for c in cmds:
            moves.append({"cmd": c.upper(), "x": coords.get("X"), "y": coords.get("Y"),
                          "f": coords.get("F"), "s": coords.get("S"), "raw": raw_line})
    return moves

def _dist(a, b):
    if a is None or b is None: return 0.0
    ax, ay = a.get("x") or 0, a.get("y") or 0
    bx, by = b.get("x") or 0, b.get("y") or 0
    return math.hypot(bx-ax, by-ay)

def _in_workspace(m):
    x, y = m.get("x") or 0, m.get("y") or 0
    r = math.hypot(x, y)
    return 20.0 <= r <= 350.0

def compute_gcode_metrics(gcode: str) -> dict:
    """Compute all numeric G-code quality metrics. Returns plain dict."""
    moves = parse_gcode(gcode)
    if not moves:
        return {}

    total_cmds      = len(moves)
    unknown_cmds    = sum(1 for m in moves if m["cmd"].split(".")[0] not in VALID_CMDS)
    hallu_cmds      = sum(1 for m in moves if m["cmd"].startswith("G") and m["cmd"] not in VALID_CMDS)

    g0_moves = [m for m in moves if m["cmd"] == "G0"]
    g1_moves = [m for m in moves if m["cmd"] == "G1"]
    draw_moves = [m for m in moves if m["cmd"] in {"G1","G2","G3"} and m.get("x") is not None]
    rapid_moves= [m for m in moves if m["cmd"] == "G0" and m.get("x") is not None]
    coord_moves= draw_moves + rapid_moves

    # Out-of-bounds
    oob = sum(1 for m in coord_moves if not _in_workspace(m))
    oob_rate = oob / len(coord_moves) if coord_moves else 0.0

    # Toolpath / rapid lengths
    toolpath_mm = sum(_dist(draw_moves[i], draw_moves[i+1]) for i in range(len(draw_moves)-1))
    rapid_mm    = sum(_dist(rapid_moves[i], rapid_moves[i+1]) for i in range(len(rapid_moves)-1))
    total_mm    = toolpath_mm + rapid_mm

    # Machine time: G1 @ feedrate, G0 @ 3000mm/min
    machine_s = 0.0
    feed = 500.0
    prev = None
    for m in moves:
        if m["cmd"] == "G1":
            if m.get("f"): feed = m["f"]
            if prev and m.get("x") is not None:
                machine_s += _dist(prev, m) / (feed / 60.0)
            prev = m
        elif m["cmd"] == "G0":
            if prev and m.get("x") is not None:
                machine_s += _dist(prev, m) / (3000 / 60.0)
            prev = m

    # Avg segment, redundant, direction changes
    segs = [_dist(draw_moves[i], draw_moves[i+1]) for i in range(len(draw_moves)-1)]
    avg_seg    = (sum(segs)/len(segs)) if segs else 0.0
    redundant  = sum(1 for s in segs if s < 0.1)

    dir_changes = 0
    for i in range(1, len(draw_moves)-1):
        ax = (draw_moves[i].get("x") or 0) - (draw_moves[i-1].get("x") or 0)
        ay = (draw_moves[i].get("y") or 0) - (draw_moves[i-1].get("y") or 0)
        bx = (draw_moves[i+1].get("x") or 0) - (draw_moves[i].get("x") or 0)
        by = (draw_moves[i+1].get("y") or 0) - (draw_moves[i].get("y") or 0)
        ma, mb = math.hypot(ax,ay), math.hypot(bx,by)
        if ma > 0 and mb > 0:
            cos_a = max(-1, min(1, (ax*bx+ay*by)/(ma*mb)))
            if math.acos(cos_a) > math.radians(30):
                dir_changes += 1

    # Close path error
    if len(draw_moves) >= 2:
        cpe = _dist(draw_moves[0], draw_moves[-1])
    else:
        cpe = 0.0

    # Pen sequence state machine
    pen_down = False
    transitions = 0
    errors = 0
    for m in moves:
        c = m["cmd"]
        if c == "M3":
            if pen_down: errors += 1
            pen_down = True; transitions += 1
        elif c == "M5":
            pen_down = False; transitions += 1
        elif c == "G0":
            if pen_down: errors += 1; transitions += 1
        elif c in {"G1","G2","G3"}:
            if not pen_down: errors += 1; transitions += 1
    pen_ok = 1.0 - (errors/transitions) if transitions > 0 else 1.0

    # Syntax
    syntax_err = unknown_cmds / total_cmds if total_cmds else 0.0
    syntax_pass = 1.0 if syntax_err == 0 else 0.0

    # Coverage score: proportion of workspace bounding box used
    if coord_moves:
        xs = [m.get("x") or 0 for m in coord_moves]
        ys = [m.get("y") or 0 for m in coord_moves]
        bb = (max(xs)-min(xs)) * (max(ys)-min(ys))
        coverage = min(1.0, bb / (700*700))
    else:
        coverage = 0.0

    workspace_safe = 1.0 - oob_rate

    return {
        "nr_g0_moves": len(g0_moves),
        "nr_g1_moves": len(g1_moves),
        "toolpath_length_mm": round(toolpath_mm, 2),
        "rapid_length_mm": round(rapid_mm, 2),
        "machine_time_s": round(machine_s, 2),
        "avg_segment_mm": round(avg_seg, 2),
        "direction_changes": dir_changes,
        "close_path_error_mm": round(cpe, 2),
        "rapid_ratio": round(rapid_mm/total_mm, 3) if total_mm > 0 else 0.0,
        "redundant_moves": redundant,
        "out_of_bounds_rate": round(oob_rate, 4),
        "syntax_error_rate": round(syntax_err, 4),
        "hallucination_rate": round(hallu_cmds/total_cmds, 4) if total_cmds else 0.0,
        "pen_sequence_ok": round(pen_ok, 4),
        "syntax_pass": syntax_pass,
        "workspace_safe": round(workspace_safe, 4),
        "coverage_score": round(coverage, 4),
    }

# ===========================================================================
# NLP METRICS (cross-pipeline: A vs B)
# ===========================================================================
def tokenize_gcode(text: str) -> list:
    """Tokenize G-code into normalized token list."""
    tokens = []
    for line in text.splitlines():
        line = COMMENT_RE.sub("", line).strip().upper()
        tokens.extend(line.split())
    return tokens

def compute_f1_token(text_a: str, text_b: str) -> float:
    """Token-level F1 between two G-code strings."""
    ta = set(tokenize_gcode(text_a))
    tb = set(tokenize_gcode(text_b))
    if not ta or not tb: return 0.0
    precision = len(ta & tb) / len(tb)
    recall    = len(ta & tb) / len(ta)
    if precision + recall == 0: return 0.0
    return round(2*precision*recall/(precision+recall), 4)

def compute_rouge_l(text_a: str, text_b: str) -> float:
    """ROUGE-L (LCS-based) between two token lists."""
    a = tokenize_gcode(text_a)
    b = tokenize_gcode(text_b)
    if not a or not b: return 0.0
    # LCS length via DP
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(1, m+1):
        for j in range(1, n+1):
            dp[i][j] = dp[i-1][j-1]+1 if a[i-1]==b[j-1] else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    p = lcs/n; r = lcs/m
    return round(2*p*r/(p+r), 4) if p+r > 0 else 0.0

def compute_bleu(text_a: str, text_b: str) -> float:
    """Sentence BLEU: A=hypothesis, B=reference."""
    if not _NLTK_OK: return 0.0
    try:
        hyp = tokenize_gcode(text_a)
        ref = [tokenize_gcode(text_b)]
        if not hyp or not ref[0]: return 0.0
        sf = SmoothingFunction().method1
        return round(sentence_bleu(ref, hyp, smoothing_function=sf), 4)
    except Exception:
        return 0.0

# ===========================================================================
# OLLAMA CLIENT
# ===========================================================================
def call_ollama(system_prompt: str, user_prompt: str, model_name: str,
                timeout: int = 180) -> dict:
    """
    Returns dict: {text, tokens_out, tokens_per_second, latency_s, ttft_s, error}
    Uses non-streaming but extracts eval_count / eval_duration from Ollama response.
    """
    full_prompt = f"{system_prompt}\n\nUser request: {user_prompt}\nOutput:"
    t0 = time.time()
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model_name, "prompt": full_prompt, "stream": False},
            timeout=timeout
        )
        elapsed = time.time() - t0
        if resp.status_code != 200:
            return {"text": "", "tokens_out": 0, "tokens_per_second": 0.0,
                    "latency_s": elapsed, "ttft_s": elapsed, "error": f"HTTP {resp.status_code}"}
        data = resp.json()
        text = data.get("response", "").strip()
        tok_out = data.get("eval_count", len(text.split()))
        eval_dur_ns = data.get("eval_duration", 0)
        tok_ps = (tok_out / (eval_dur_ns/1e9)) if eval_dur_ns > 0 else (tok_out / elapsed if elapsed > 0 else 0)
        # ttft approximated: prompt_eval_duration / total
        prompt_dur_ns = data.get("prompt_eval_duration", 0)
        ttft = (prompt_dur_ns / 1e9) if prompt_dur_ns > 0 else elapsed * 0.3
        return {"text": text, "tokens_out": tok_out, "tokens_per_second": round(tok_ps,2),
                "latency_s": round(elapsed,3), "ttft_s": round(ttft,3), "error": None}
    except Exception as e:
        elapsed = time.time() - t0
        return {"text": "", "tokens_out": 0, "tokens_per_second": 0.0,
                "latency_s": round(elapsed,3), "ttft_s": 0.0, "error": str(e)}

# ===========================================================================
# DSL TOOLS
# ===========================================================================
def extract_json_block(text: str) -> str:
    text = text.strip()
    try:
        parsed = json.loads(text)
        return text if isinstance(parsed, list) else "["+text+"]"
    except json.JSONDecodeError: pass
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r"(\[[\s\S]*\])", text)
    if m: return m.group(1).strip()
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0: return "["+text[start:i+1]+"]"
    return text

def compile_dsl(dsl_raw: str) -> tuple:
    """Parse DSL JSON, resolve primitives, return (gcode, n_requested, n_resolved, schema_valid)."""
    cleaned = extract_json_block(dsl_raw)
    try:
        parts = json.loads(cleaned)
        if not isinstance(parts, list): parts = [parts]
        n_req = len(parts)
        resolved = [resolve_part(p) for p in parts]
        resolved = [r for r in resolved if r]
        n_res = len(resolved)
        schema_valid = 1.0 if n_req > 0 else 0.0
        gcode = points_to_scara_gcode(resolved) if resolved else ""
        return gcode, n_req, n_res, schema_valid
    except Exception:
        return "", 0, 0, 0.0


def render_json_preview(dsl_raw: str, out_path: str) -> None:
    """Render the LLM-generated JSON DSL as a simple 2D preview image."""
    try:
        cleaned = extract_json_block(dsl_raw)
        parts = json.loads(cleaned)
        if not isinstance(parts, list):
            parts = [parts]
        paths = [p for p in (resolve_part(part) for part in parts) if p]
        if not paths:
            return
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_aspect('equal', adjustable='box')
        ax.axis('off')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        for pts in paths:
            xs = [pt[0] for pt in pts]
            ys = [pt[1] for pt in pts]
            ax.plot(xs, ys, color="#4C8BF5", linewidth=1.8)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    except Exception:
        pass


def render_svg_preview(svg_raw: str, out_path: str) -> None:
    """Render the LLM-generated SVG DSL as a 2D preview image."""
    try:
        text = svg_raw.strip()
        if not text:
            return
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.set_aspect('equal', adjustable='box')
        ax.axis('off')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        for tag, pat in [
            ("line", r"<line\b[^>]*x1=\"([^\"]*)\"[^>]*y1=\"([^\"]*)\"[^>]*x2=\"([^\"]*)\"[^>]*y2=\"([^\"]*)\"[^>]*>"),
            ("rect", r"<rect\b[^>]*x=\"([^\"]*)\"[^>]*y=\"([^\"]*)\"[^>]*width=\"([^\"]*)\"[^>]*height=\"([^\"]*)\"[^>]*>"),
            ("circle", r"<circle\b[^>]*cx=\"([^\"]*)\"[^>]*cy=\"([^\"]*)\"[^>]*r=\"([^\"]*)\"[^>]*>"),
            ("ellipse", r"<ellipse\b[^>]*cx=\"([^\"]*)\"[^>]*cy=\"([^\"]*)\"[^>]*rx=\"([^\"]*)\"[^>]*ry=\"([^\"]*)\"[^>]*>"),
            ("path", r"<path\b[^>]*d=\"([^\"]*)\"[^>]*>"),
            ("polyline", r"<polyline\b[^>]*points=\"([^\"]*)\"[^>]*>"),
        ]:
            for m in re.finditer(pat, text, re.IGNORECASE | re.DOTALL):
                try:
                    if tag == "line":
                        x1, y1, x2, y2 = map(float, m.groups())
                        ax.plot([x1, x2], [y1, y2], color="#F5A623", linewidth=1.8)
                    elif tag == "rect":
                        x, y, w, h = map(float, m.groups())
                        ax.plot([x, x + w, x + w, x, x], [y, y, y + h, y + h, y], color="#7BC67E", linewidth=1.8)
                    elif tag == "circle":
                        cx, cy, r = map(float, m.groups())
                        circ = plt.Circle((cx, cy), r, fill=False, edgecolor="#7BC67E", linewidth=1.8)
                        ax.add_patch(circ)
                    elif tag == "ellipse":
                        cx, cy, rx, ry = map(float, m.groups())
                        ax.add_patch(plt.Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False, edgecolor="#7BC67E", linewidth=1.8))
                    else:
                        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", m.group(1))]
                        if len(nums) >= 2:
                            xs = nums[0::2]
                            ys = nums[1::2]
                            ax.plot(xs, ys, color="#F5A623", linewidth=1.8)
                except (ValueError, TypeError, Exception):
                    # Gracefully skip malformed items instead of crashing
                    pass
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    except Exception:
        pass


def compile_svg_dsl(svg_raw: str) -> tuple:
    """Convert simple SVG markup into analytical G-code using sampled line/shape coordinates."""
    text = svg_raw.strip()
    if not text:
        return "", 0, 0, 0.0

    paths = []

    # Basic SVG tags: <line>, <rect>, <circle>, <ellipse>, <path>, <polyline>
    for tag, pat in [
        ("line", r"<line\b[^>]*x1=\"([^\"]*)\"[^>]*y1=\"([^\"]*)\"[^>]*x2=\"([^\"]*)\"[^>]*y2=\"([^\"]*)\"[^>]*>"),
        ("rect", r"<rect\b[^>]*x=\"([^\"]*)\"[^>]*y=\"([^\"]*)\"[^>]*width=\"([^\"]*)\"[^>]*height=\"([^\"]*)\"[^>]*>"),
        ("circle", r"<circle\b[^>]*cx=\"([^\"]*)\"[^>]*cy=\"([^\"]*)\"[^>]*r=\"([^\"]*)\"[^>]*>"),
        ("ellipse", r"<ellipse\b[^>]*cx=\"([^\"]*)\"[^>]*cy=\"([^\"]*)\"[^>]*rx=\"([^\"]*)\"[^>]*ry=\"([^\"]*)\"[^>]*>"),
        ("path", r"<path\b[^>]*d=\"([^\"]*)\"[^>]*>"),
        ("polyline", r"<polyline\b[^>]*points=\"([^\"]*)\"[^>]*>"),
    ]:
        for m in re.finditer(pat, text, re.IGNORECASE | re.DOTALL):
            try:
                if tag == "line":
                    x1, y1, x2, y2 = map(float, m.groups())
                    paths.append([[x1, y1], [x2, y2]])
                elif tag == "rect":
                    x, y, w, h = map(float, m.groups())
                    paths.append([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])
                elif tag == "circle":
                    cx, cy, r = map(float, m.groups())
                    pts = [[cx + r * math.cos(2 * math.pi * i / 48), cy + r * math.sin(2 * math.pi * i / 48)] for i in range(49)]
                    pts.append(pts[0])
                    paths.append(pts)
                elif tag == "ellipse":
                    cx, cy, rx, ry = map(float, m.groups())
                    pts = [[cx + rx * math.cos(2 * math.pi * i / 48), cy + ry * math.sin(2 * math.pi * i / 48)] for i in range(49)]
                    pts.append(pts[0])
                    paths.append(pts)
                else:
                    raw = m.group(1)
                    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", raw)]
                    if len(nums) >= 2:
                        pts = [[nums[i], nums[i + 1]] for i in range(0, len(nums) - 1, 2)]
                        if pts:
                            paths.append(pts)
            except (ValueError, TypeError, Exception):
                # Gracefully skip malformed items instead of crashing
                pass

    if not paths:
        try:
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", text)]
            if len(nums) >= 4:
                paths = [[[nums[i], nums[i + 1]], [nums[i + 2], nums[i + 3]]] for i in range(0, len(nums) - 3, 2)]
        except Exception:
            pass

    n_req = max(len(paths), 1) if text else 0
    resolved = [p for p in paths if p]
    n_res = len(resolved)
    schema_valid = 1.0 if n_req > 0 else 0.0
    gcode = points_to_scara_gcode(resolved) if resolved else ""
    return gcode, n_req, n_res, schema_valid

# ===========================================================================
# SCORE S (din metodologie)
# ===========================================================================
def compute_score_s(ws: float, sp: float, pen: float, dc: float) -> float:
    return round(0.35*ws + 0.25*sp + 0.25*pen + 0.15*dc, 4)

# ===========================================================================
# BENCHMARK RUNNER
# ===========================================================================
def run_one_prompt(p_id, p_text, model: ModelConfig) -> tuple:
    """
    Run pipeline A and B for a single prompt.
    Returns (PromptResult_A, PromptResult_B).
    """
    ts = datetime.datetime.now().isoformat(timespec="seconds")

    # ---- Pipeline A ----
    resp_a = call_ollama(CNC_DIRECT_SYSTEM_PROMPT, p_text, model.ollama_name)
    gcode_a = resp_a["text"]
    run_a = SingleRun(seed=0, gcode=gcode_a, tokens_out=resp_a["tokens_out"],
                      elapsed_s=resp_a["latency_s"], ttft_s=resp_a["ttft_s"],
                      error=resp_a["error"], timestamp=ts)
    gm_a = compute_gcode_metrics(gcode_a)
    ma = PipelineAMetrics(
        latency_s          = resp_a["latency_s"],
        tokens_out         = resp_a["tokens_out"],
        tokens_per_second  = resp_a["tokens_per_second"],
        ttft_s             = resp_a["ttft_s"],
        syntax_pass        = gm_a.get("syntax_pass",0),
        workspace_safe     = gm_a.get("workspace_safe",0),
        pen_sequence_ok    = gm_a.get("pen_sequence_ok",0),
        out_of_bounds_rate = gm_a.get("out_of_bounds_rate",0),
        syntax_error_rate  = gm_a.get("syntax_error_rate",0),
        hallucination_rate = gm_a.get("hallucination_rate",0),
        toolpath_length_mm = gm_a.get("toolpath_length_mm",0),
        rapid_length_mm    = gm_a.get("rapid_length_mm",0),
        machine_time_s     = gm_a.get("machine_time_s",0),
        close_path_error_mm= gm_a.get("close_path_error_mm",0),
        rapid_ratio        = gm_a.get("rapid_ratio",0),
        avg_segment_mm     = gm_a.get("avg_segment_mm",0),
        direction_changes  = gm_a.get("direction_changes",0),
        coverage_score     = gm_a.get("coverage_score",0),
        redundant_moves    = gm_a.get("redundant_moves",0),
        nr_g1_moves        = gm_a.get("nr_g1_moves",0),
        nr_g0_moves        = gm_a.get("nr_g0_moves",0),
        task_success_rate  = 1.0 if gm_a.get("workspace_safe",0) > 0.8 else 0.0,
    )
    ma.drawing_completeness = 0.5  # conservative fallback for pipeline A

    # ---- Pipeline B (JSON DSL) ----
    resp_b = call_ollama(CNC_DSL_JSON_SYSTEM_PROMPT, p_text, model.ollama_name)
    dsl_raw = resp_b["text"]
    if SAVE_PREVIEWS:
        render_json_preview(dsl_raw, os.path.join(FORMS_DIR, f"{model.key}_{p_id}_B_preview.png"))
    gcode_b, n_req, n_res, schema_valid = compile_dsl(dsl_raw)
    run_b = SingleRun(seed=0, gcode=gcode_b, tokens_out=resp_b["tokens_out"],
                      elapsed_s=resp_b["latency_s"], ttft_s=resp_b["ttft_s"],
                      error=resp_b["error"], dsl_raw=dsl_raw, timestamp=ts)
    gm_b = compute_gcode_metrics(gcode_b) if gcode_b else {}
    drawing_completeness_b = (n_res/n_req) if n_req > 0 else 0.0
    mb = PipelineBMetrics(
        latency_s           = resp_b["latency_s"],
        tokens_out          = resp_b["tokens_out"],
        tokens_per_second   = resp_b["tokens_per_second"],
        ttft_s              = resp_b["ttft_s"],
        dsl_schema_valid    = schema_valid,
        drawing_completeness= drawing_completeness_b,
        syntax_pass         = gm_b.get("syntax_pass",1) if gcode_b else 1.0,  # compiler guarantees it
        workspace_safe      = gm_b.get("workspace_safe",1) if gcode_b else 0.0,
        pen_sequence_ok     = gm_b.get("pen_sequence_ok",1) if gcode_b else 0.0,
        out_of_bounds_rate  = gm_b.get("out_of_bounds_rate",0),
        syntax_error_rate   = gm_b.get("syntax_error_rate",0),
        hallucination_rate  = gm_b.get("hallucination_rate",0),
        toolpath_length_mm  = gm_b.get("toolpath_length_mm",0),
        rapid_length_mm     = gm_b.get("rapid_length_mm",0),
        machine_time_s      = gm_b.get("machine_time_s",0),
        close_path_error_mm = gm_b.get("close_path_error_mm",0),
        rapid_ratio         = gm_b.get("rapid_ratio",0),
        avg_segment_mm      = gm_b.get("avg_segment_mm",0),
        direction_changes   = gm_b.get("direction_changes",0),
        coverage_score      = gm_b.get("coverage_score",0),
        nr_g1_moves         = gm_b.get("nr_g1_moves",0),
        nr_g0_moves         = gm_b.get("nr_g0_moves",0),
    )

    # NLP cross-pipeline
    ma.bleu_score = compute_bleu(gcode_a, gcode_b)
    ma.rouge_l    = compute_rouge_l(gcode_a, gcode_b)
    ma.f1_token   = compute_f1_token(gcode_a, gcode_b)
    mb.bleu_score = ma.bleu_score
    mb.rouge_l    = ma.rouge_l
    mb.f1_token   = ma.f1_token
    mb.semantic_equiv = ma.f1_token   # proxy

    # Scores S
    ma.score_S = compute_score_s(ma.workspace_safe, ma.syntax_pass, ma.pen_sequence_ok, ma.drawing_completeness)
    mb.score_S = compute_score_s(mb.workspace_safe, mb.syntax_pass, mb.pen_sequence_ok, mb.drawing_completeness)

    # ---- Pipeline C (SVG DSL) ----
    resp_c = call_ollama(CNC_DSL_SVG_SYSTEM_PROMPT, p_text, model.ollama_name)
    dsl_raw_c = resp_c["text"]
    if SAVE_PREVIEWS:
        render_svg_preview(dsl_raw_c, os.path.join(FORMS_DIR, f"{model.key}_{p_id}_C_preview.png"))
    gcode_c, n_req_c, n_res_c, schema_valid_c = compile_svg_dsl(dsl_raw_c)
    run_c = SingleRun(seed=0, gcode=gcode_c, tokens_out=resp_c["tokens_out"],
                      elapsed_s=resp_c["latency_s"], ttft_s=resp_c["ttft_s"],
                      error=resp_c["error"], dsl_raw=dsl_raw_c, timestamp=ts)
    gm_c = compute_gcode_metrics(gcode_c) if gcode_c else {}
    drawing_completeness_c = (n_res_c/n_req_c) if n_req_c > 0 else 0.0
    mc = PipelineBMetrics(
        latency_s           = resp_c["latency_s"],
        tokens_out          = resp_c["tokens_out"],
        tokens_per_second   = resp_c["tokens_per_second"],
        ttft_s              = resp_c["ttft_s"],
        dsl_schema_valid    = schema_valid_c,
        drawing_completeness= drawing_completeness_c,
        syntax_pass         = gm_c.get("syntax_pass",1) if gcode_c else 1.0,
        workspace_safe      = gm_c.get("workspace_safe",1) if gcode_c else 0.0,
        pen_sequence_ok     = gm_c.get("pen_sequence_ok",1) if gcode_c else 0.0,
        out_of_bounds_rate  = gm_c.get("out_of_bounds_rate",0),
        syntax_error_rate   = gm_c.get("syntax_error_rate",0),
        hallucination_rate  = gm_c.get("hallucination_rate",0),
        toolpath_length_mm  = gm_c.get("toolpath_length_mm",0),
        rapid_length_mm     = gm_c.get("rapid_length_mm",0),
        machine_time_s      = gm_c.get("machine_time_s",0),
        close_path_error_mm = gm_c.get("close_path_error_mm",0),
        rapid_ratio         = gm_c.get("rapid_ratio",0),
        avg_segment_mm      = gm_c.get("avg_segment_mm",0),
        direction_changes   = gm_c.get("direction_changes",0),
        coverage_score      = gm_c.get("coverage_score",0),
        nr_g1_moves         = gm_c.get("nr_g1_moves",0),
        nr_g0_moves         = gm_c.get("nr_g0_moves",0),
    )
    mc.bleu_score = compute_bleu(gcode_a, gcode_c)
    mc.rouge_l    = compute_rouge_l(gcode_a, gcode_c)
    mc.f1_token   = compute_f1_token(gcode_a, gcode_c)
    mc.semantic_equiv = mc.f1_token
    mc.score_S = compute_score_s(mc.workspace_safe, mc.syntax_pass, mc.pen_sequence_ok, mc.drawing_completeness)

    pr_a = PromptResult(p_id, p_text, "A", model.key, run=run_a, metrics_a=ma)
    pr_b = PromptResult(p_id, p_text, "B", model.key, run=run_b, metrics_b=mb)
    pr_c = PromptResult(p_id, p_text, "C", model.key, run=run_c, metrics_c=mc)
    return pr_a, pr_b, pr_c

def _avg_field(results: list, pipeline: str, field_name: str) -> float:
    vals = []
    for pr in results:
        if pipeline == "A":
            m = pr.metrics_a
        elif pipeline == "B":
            m = pr.metrics_b
        else:
            m = pr.metrics_c
        if m:
            v = getattr(m, field_name, 0)
            if isinstance(v, (int, float)):
                vals.append(v)
    return round(sum(vals)/len(vals), 4) if vals else 0.0

def _sum_field(results: list, pipeline: str, field_name: str) -> float:
    total = 0
    for pr in results:
        if pipeline == "A":
            m = pr.metrics_a
        elif pipeline == "B":
            m = pr.metrics_b
        else:
            m = pr.metrics_c
        if m:
            v = getattr(m, field_name, 0)
            if isinstance(v, (int, float)):
                total += v
    return total

def run_model_benchmark(model: ModelConfig, prompts: list, jsonl_path: str) -> ModelResult:
    mr = ModelResult(model_id=model.key, model_name=model.label)
    n  = len(prompts)

    bar = "#" * 72
    print(f"\n{bar}")
    print(f"  MODEL: {model.label}  ({model.ollama_name})  |  {n} prompturi")
    print(f"{bar}\n")

    for idx, (p_id, p_text) in enumerate(prompts, 1):
        short = p_text[:60]+"..." if len(p_text)>60 else p_text
        print(f"  [{idx:03d}/{n}] {p_id}: {short}")
        pr_a, pr_b, pr_c = run_one_prompt(p_id, p_text, model)
        mr.prompt_results_a.append(pr_a)
        mr.prompt_results_b.append(pr_b)
        mr.prompt_results_c.append(pr_c)

        ma, mb, mc = pr_a.metrics_a, pr_b.metrics_b, pr_c.metrics_c
        print(f"          A: ws={ma.workspace_safe:.2f} sp={ma.syntax_pass:.0f} "
              f"pen={ma.pen_sequence_ok:.2f} S={ma.score_S:.2f}  "
              f"lat={ma.latency_s:.1f}s  tok/s={ma.tokens_per_second:.1f}")
        print(f"          B: ws={mb.workspace_safe:.2f} sp={mb.syntax_pass:.0f} "
              f"pen={mb.pen_sequence_ok:.2f} S={mb.score_S:.2f}  "
              f"dsl={mb.dsl_schema_valid:.0f} dc={mb.drawing_completeness:.2f}")
        print(f"          C: ws={mc.workspace_safe:.2f} sp={mc.syntax_pass:.0f} "
              f"pen={mc.pen_sequence_ok:.2f} S={mc.score_S:.2f}  "
              f"dsl={mc.dsl_schema_valid:.0f} dc={mc.drawing_completeness:.2f}")

        # Write JSONL
        with open(jsonl_path, "a", encoding="utf-8") as f:
            row = {
                "model": model.key, "prompt_id": p_id,
                "a": {k: getattr(ma, k) for k in ma.__dataclass_fields__},
                "b": {k: getattr(mb, k) for k in mb.__dataclass_fields__},
                "c": {k: getattr(mc, k) for k in mc.__dataclass_fields__},
                "gcode_a": pr_a.run.gcode if pr_a.run else "",
                "gcode_b": pr_b.run.gcode if pr_b.run else "",
                "gcode_c": pr_c.run.gcode if pr_c.run else "",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Aggregate
    a_fields = PipelineAMetrics.__dataclass_fields__
    b_fields = PipelineBMetrics.__dataclass_fields__
    for f in a_fields:
        v = _avg_field(mr.prompt_results_a, "A", f)
        setattr(mr.agg_a, f, v)
    for f in b_fields:
        v = _avg_field(mr.prompt_results_b, "B", f)
        setattr(mr.agg_b, f, v)
    for f in b_fields:
        v = _avg_field(mr.prompt_results_c, "C", f)
        setattr(mr.agg_c, f, v)

    print(f"\n  SUMAR {model.label}:")
    print(f"    Pipeline A — Score S: {mr.agg_a.score_S:.3f}  ws:{mr.agg_a.workspace_safe:.3f}  "
          f"pen:{mr.agg_a.pen_sequence_ok:.3f}  tok/s:{mr.agg_a.tokens_per_second:.1f}")
    print(f"    Pipeline B — Score S: {mr.agg_b.score_S:.3f}  ws:{mr.agg_b.workspace_safe:.3f}  "
          f"dsl_valid:{mr.agg_b.dsl_schema_valid:.3f}  dc:{mr.agg_b.drawing_completeness:.3f}")
    print(f"    Pipeline C — Score S: {mr.agg_c.score_S:.3f}  ws:{mr.agg_c.workspace_safe:.3f}  "
          f"dsl_valid:{mr.agg_c.dsl_schema_valid:.3f}  dc:{mr.agg_c.drawing_completeness:.3f}")
    return mr

# ===========================================================================
# CHARTS
# ===========================================================================
PALETTE_A = "#4C8BF5"
PALETTE_B = "#F5A623"
PALETTE_C = "#7BC67E"
LEVELS    = {"N1": 50, "N2": 50, "N3": 50}

def _savefig(fig, name):
    os.makedirs(CHARTS_DIR, exist_ok=True)
    path = os.path.join(CHARTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [chart] Saved: {path}")

def _labels(results: list) -> list:
    return [r.model_name for r in results]

# Chart 1 — Score S per model
def chart_score_s(results: List[ModelResult]):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results)
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x-w, [r.agg_a.score_S for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.score_S for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.score_S for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score S"); ax.set_ylim(0,1)
    ax.set_title("Score S compozit per model — JSON vs SVG DSL")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "01_score_s.png")

# Chart 2 — Workspace safety
def chart_workspace_safe(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    ax.bar(x-w, [r.agg_a.workspace_safe for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.workspace_safe for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.workspace_safe for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("workspace_safe (0–1)"); ax.set_ylim(0,1)
    ax.set_title("Workspace Safety — fractia de coordonate in zona 20≤r≤350mm")
    ax.axhline(1.0, color="green", linestyle="--", alpha=0.5, label="Ideal")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "02_workspace_safe.png")

# Chart 3 — Pen sequence OK
def chart_pen_sequence(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    ax.bar(x-w, [r.agg_a.pen_sequence_ok for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.pen_sequence_ok for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.pen_sequence_ok for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("pen_sequence_ok (0–1)"); ax.set_ylim(0,1)
    ax.set_title("Pen Sequence OK — M5 inainte de G0, M3 inainte de G1")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "03_pen_sequence.png")

# Chart 4 — Latency
def chart_latency(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    ax.bar(x-w, [r.agg_a.latency_s for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.latency_s for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.latency_s for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Latenta medie (s)"); ax.set_title("Latenta medie per prompt per pipeline")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "04_latency.png")

# Chart 5 — Tokens per second
def chart_tokens_per_second(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    ax.bar(x-w, [r.agg_a.tokens_per_second for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.tokens_per_second for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.tokens_per_second for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Tokens/secunda"); ax.set_title("Viteza de inferenta (tok/s)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "05_tokens_per_second.png")

# Chart 6 — Toolpath vs Rapid length
def chart_toolpath(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    
    # Pipeline A
    a_toolpath = [r.agg_a.toolpath_length_mm for r in results]
    a_rapid = [r.agg_a.rapid_length_mm for r in results]
    ax.bar(x-w, a_toolpath, w, label="A toolpath", color=PALETTE_A)
    ax.bar(x-w, a_rapid, w, bottom=a_toolpath, label="A rapid", color="#A8C8FF")
    
    # Pipeline B
    b_toolpath = [r.agg_b.toolpath_length_mm for r in results]
    b_rapid = [r.agg_b.rapid_length_mm for r in results]
    ax.bar(x, b_toolpath, w, label="B toolpath", color=PALETTE_B)
    ax.bar(x, b_rapid, w, bottom=b_toolpath, label="B rapid", color="#FFD080")
    
    # Pipeline C
    c_toolpath = [r.agg_c.toolpath_length_mm for r in results]
    c_rapid = [r.agg_c.rapid_length_mm for r in results]
    ax.bar(x+w, c_toolpath, w, label="C toolpath", color=PALETTE_C)
    ax.bar(x+w, c_rapid, w, bottom=c_toolpath, label="C rapid", color="#BBE2C0")
    
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("mm (medie per prompt)"); ax.set_title("Toolpath vs Rapid length (stacked)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "06_toolpath_vs_rapid.png")

# Chart 7 — Out-of-bounds per level
def chart_oob_per_level(results):
    fig, ax = plt.subplots(figsize=(11,5))
    level_keys = ["N1","N2","N3"]
    n_models = len(results)
    x = np.arange(3); w = 0.8/n_models
    colors = plt.cm.tab10(np.linspace(0,1,n_models))
    for mi, mr in enumerate(results):
        a_oob_per_level = []
        for lvl in level_keys:
            prs = [pr for pr in mr.prompt_results_a if pr.prompt_id.startswith(lvl)]
            v = _avg_field(prs, "A", "out_of_bounds_rate")
            a_oob_per_level.append(v)
        offset = (mi - n_models/2 + 0.5) * w
        ax.bar(x + offset, a_oob_per_level, w, label=mr.model_name, color=colors[mi])
    ax.set_xticks(x); ax.set_xticklabels(["Nivel 1","Nivel 2","Nivel 3"])
    ax.set_ylabel("Out-of-bounds rate (Pipeline A)"); ax.set_ylim(0,1)
    ax.set_title("Rata de erori workspace per nivel de dificultate")
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "07_oob_per_level.png")

# Chart 8 — Radar chart
def chart_radar(results):
    metrics_labels = ["workspace_safe","syntax_pass","pen_sequence_ok",
                      "score_S","drawing_completeness","coverage_score"]
    n = len(metrics_labels)
    angles = [2*math.pi*i/n for i in range(n)] + [0]

    fig, axes = plt.subplots(1, 3, figsize=(18,6), subplot_kw={"projection":"polar"})
    colors = plt.cm.tab10(np.linspace(0,1,len(results)))

    for ax, pipeline in zip(axes, ["A","B","C"]):
        for ci, mr in enumerate(results):
            if pipeline == "A":
                agg = mr.agg_a
            elif pipeline == "B":
                agg = mr.agg_b
            else:
                agg = mr.agg_c
            vals = [getattr(agg, m, 0) for m in metrics_labels] + [getattr(agg, metrics_labels[0], 0)]
            ax.plot(angles, vals, color=colors[ci], linewidth=1.5, label=mr.model_name)
            ax.fill(angles, vals, color=colors[ci], alpha=0.1)
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(metrics_labels, size=8)
        ax.set_ylim(0,1); ax.set_title(f"Pipeline {pipeline}", pad=15)
        ax.legend(loc="upper right", bbox_to_anchor=(1.35,1.1), fontsize=7)
    fig.suptitle("Radar — comparatie metrici per model", fontsize=13)
    _savefig(fig, "08_radar.png")

# Chart 9 — Heatmap
def chart_heatmap(results):
    metrics_a = ["score_S","workspace_safe","syntax_pass","pen_sequence_ok",
                 "tokens_per_second","latency_s","out_of_bounds_rate",
                 "toolpath_length_mm","rapid_ratio","coverage_score",
                 "hallucination_rate","bleu_score","rouge_l","f1_token"]
    labels = [r.model_name for r in results]
    data_a = np.array([[getattr(r.agg_a, m, 0) for m in metrics_a] for r in results])
    # Normalize each column 0-1
    col_min = data_a.min(axis=0); col_max = data_a.max(axis=0)
    rng = np.where(col_max-col_min > 0, col_max-col_min, 1)
    norm = (data_a - col_min) / rng

    fig, ax = plt.subplots(figsize=(14,6))
    im = ax.imshow(norm.T, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticks(range(len(metrics_a))); ax.set_yticklabels(metrics_a)
    plt.colorbar(im, ax=ax, label="Valoare normalizata (0=rau, 1=bun)")
    ax.set_title("Heatmap metrici Pipeline A — toate modelele (valori normalizate)")
    _savefig(fig, "09_heatmap_a.png")

# Chart 10 — Score S per level (line)
def chart_score_per_level(results):
    fig, axes = plt.subplots(1,3, figsize=(18,5), sharey=True)
    colors = plt.cm.tab10(np.linspace(0,1,len(results)))
    level_keys = ["N1","N2","N3"]
    for ax, pipeline in zip(axes, ["A","B","C"]):
        for ci, mr in enumerate(results):
            if pipeline == "A":
                prs = mr.prompt_results_a
            elif pipeline == "B":
                prs = mr.prompt_results_b
            else:
                prs = mr.prompt_results_c
            scores = []
            for lvl in level_keys:
                lvl_prs = [pr for pr in prs if pr.prompt_id.startswith(lvl)]
                scores.append(_avg_field(lvl_prs, pipeline, "score_S"))
            ax.plot(level_keys, scores, marker="o", color=colors[ci], label=mr.model_name, linewidth=2)
        ax.set_title(f"Pipeline {pipeline}"); ax.set_ylabel("Score S mediu"); ax.set_ylim(0,1)
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("Score S mediu pe nivel de dificultate (N1/N2/N3)")
    _savefig(fig, "10_score_per_level.png")

# Chart 11 — TTFT
def chart_ttft(results):
    fig, ax = plt.subplots(figsize=(10,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.25
    ax.bar(x-w, [r.agg_a.ttft_s for r in results], w, label="Pipeline A", color=PALETTE_A)
    ax.bar(x,   [r.agg_b.ttft_s for r in results], w, label="Pipeline B (JSON DSL)", color=PALETTE_B)
    ax.bar(x+w, [r.agg_c.ttft_s for r in results], w, label="Pipeline C (SVG DSL)", color=PALETTE_C)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("TTFT (s)"); ax.set_title("Time to First Token mediu per model")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "11_ttft.png")

# Chart 12 — DSL completeness vs drawing_completeness (B & C)
def chart_dsl_completeness(results):
    fig, ax = plt.subplots(figsize=(12,5))
    labels = _labels(results); x = np.arange(len(labels)); w = 0.2
    ax.bar(x-1.5*w, [r.agg_b.dsl_schema_valid for r in results], w, label="B DSL schema valid", color=PALETTE_B)
    ax.bar(x-0.5*w, [r.agg_b.drawing_completeness for r in results], w, label="B Drawing completeness", color="#FFD080")
    ax.bar(x+0.5*w, [r.agg_c.dsl_schema_valid for r in results], w, label="C DSL schema valid", color=PALETTE_C)
    ax.bar(x+1.5*w, [r.agg_c.drawing_completeness for r in results], w, label="C Drawing completeness", color="#BBE2C0")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Rata (0–1)"); ax.set_ylim(0,1)
    ax.set_title("Pipeline B & C — DSL schema validity si Drawing completeness")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    _savefig(fig, "12_dsl_completeness.png")

def generate_all_charts(results: List[ModelResult]):
    print("\n  Generare grafice...")
    chart_score_s(results)
    chart_workspace_safe(results)
    chart_pen_sequence(results)
    chart_latency(results)
    chart_tokens_per_second(results)
    chart_toolpath(results)
    chart_oob_per_level(results)
    chart_radar(results)
    chart_heatmap(results)
    chart_score_per_level(results)
    chart_ttft(results)
    chart_dsl_completeness(results)

# ===========================================================================
# FINAL SUMMARY TABLE
# ===========================================================================
def print_summary(results: List[ModelResult]):
    print("\n" + "="*80)
    print("  SUMAR FINAL")
    print("="*80)
    hdr = (f"{'Model':<22} {'A_Score':>8} {'A_ws':>6} {'A_pen':>6} {'A_tok/s':>8}"
           f"  {'B_Score':>8} {'B_ws':>6} {'B_dsl':>6} {'B_dc':>6}"
           f"  {'C_Score':>8} {'C_ws':>6} {'C_dsl':>6} {'C_dc':>6}")
    print(hdr)
    print("-"*len(hdr))
    for r in results:
        print(f"{r.model_name:<22} "
              f"{r.agg_a.score_S:>8.3f} {r.agg_a.workspace_safe:>6.3f} "
              f"{r.agg_a.pen_sequence_ok:>6.3f} {r.agg_a.tokens_per_second:>8.1f}  "
              f"{r.agg_b.score_S:>8.3f} {r.agg_b.workspace_safe:>6.3f} "
              f"{r.agg_b.dsl_schema_valid:>6.3f} {r.agg_b.drawing_completeness:>6.3f}  "
              f"{r.agg_c.score_S:>8.3f} {r.agg_c.workspace_safe:>6.3f} "
              f"{r.agg_c.dsl_schema_valid:>6.3f} {r.agg_c.drawing_completeness:>6.3f}")
    print("="*80)

# ===========================================================================
# ENTRY POINT
# ===========================================================================
def execute_dual_pipeline_benchmark():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    jsonl_path = os.path.join(RESULTS_DIR, f"benchmark_{ts}.jsonl")

    print("="*80)
    print("  BENCHMARK TRIPLE-PIPELINE — DrawBot SCARA v3")
    print(f"  {len(MODELS)} modele x {len(ALL_PROMPTS)} prompturi x 3 pipeline-uri")
    print(f"  Rezultate: {RESULTS_DIR}")
    print("="*80)

    all_results: List[ModelResult] = []
    grand_t0 = time.time()

    for mi, model in enumerate(MODELS, 1):
        print(f"\n[{mi}/{len(MODELS)}] Porneste modelul: {model.label}")
        mr = run_model_benchmark(model, ALL_PROMPTS, jsonl_path)
        all_results.append(mr)

    print(f"\nTimp total: {(time.time()-grand_t0)/60:.1f} minute")
    print_summary(all_results)
    if SAVE_CHARTS:
        generate_all_charts(all_results)

    # Save JSON summary
    summary_path = os.path.join(RESULTS_DIR, f"summary_{ts}.json")
    summary = []
    for r in all_results:
        summary.append({
            "model_id": r.model_id, "model_name": r.model_name,
            "pipeline_a": {k: getattr(r.agg_a, k) for k in r.agg_a.__dataclass_fields__},
            "pipeline_b": {k: getattr(r.agg_b, k) for k in r.agg_b.__dataclass_fields__},
            "pipeline_c": {k: getattr(r.agg_c, k) for k in r.agg_c.__dataclass_fields__},
        })
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  Sumar JSON: {summary_path}")
    if SAVE_CHARTS:
        print(f"  Grafice:    {CHARTS_DIR}")


if __name__ == "__main__":
    execute_dual_pipeline_benchmark()
