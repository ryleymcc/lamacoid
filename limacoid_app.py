from __future__ import annotations

import base64
import http.client
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zipfile
import zlib
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from xml.sax.saxutils import escape

import numpy as np
import streamlit as st
import trimesh
from trimesh.exchange.stl import load_stl
from updater import RELEASES, VERSION, Release, check_for_update, install_update
from build123d import (
    Align,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Location,
    Locations,
    Plane,
    Rectangle,
    RectangleRounded,
    Text,
    export_stl,
    extrude,
    fillet,
    insert,
)

# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------
MM_PER_INCH = 25.4
UNIT_SYSTEMS = {"mm": "Metric (mm)", "in": "Standard (in)"}
MAX_BATCH_LABELS = 60
MODE_LABEL_LIST = "Batch (label list)"

PLATE_PRESETS: dict[str, tuple[float, float]] = {
    "Bambu 256 × 256 mm": (256.0, 256.0),
    "Bambu A1 Mini 180 × 180 mm": (180.0, 180.0),
    "220 × 220 mm": (220.0, 220.0),
    "Custom": (256.0, 256.0),
}

FONT_OPTIONS = [
    "Arial",
    "Verdana",
    "Georgia",
    "Courier New",
    "Impact",
    "Times New Roman",
]

STYLE_EMBOSSED = "Embossed (raised)"
STYLE_DEBOSSED = "Debossed (engraved)"
STYLE_FLUSH = "Flush inlay"
STYLE_LAYERED = "Layered lamacoid (color under text)"

# Standard 6-dot Grade 1 Braille map (dots numbered 1-3 left col, 4-6 right col)
BRAILLE_ALPHA: dict[str, tuple[int, ...]] = {
    "a": (1,),
    "b": (1, 2),
    "c": (1, 4),
    "d": (1, 4, 5),
    "e": (1, 5),
    "f": (1, 2, 4),
    "g": (1, 2, 4, 5),
    "h": (1, 2, 5),
    "i": (2, 4),
    "j": (2, 4, 5),
    "k": (1, 3),
    "l": (1, 2, 3),
    "m": (1, 3, 4),
    "n": (1, 3, 4, 5),
    "o": (1, 3, 5),
    "p": (1, 2, 3, 4),
    "q": (1, 2, 3, 4, 5),
    "r": (1, 2, 3, 5),
    "s": (2, 3, 4),
    "t": (2, 3, 4, 5),
    "u": (1, 3, 6),
    "v": (1, 2, 3, 6),
    "w": (2, 4, 5, 6),
    "x": (1, 3, 4, 6),
    "y": (1, 3, 4, 5, 6),
    "z": (1, 3, 5, 6),
}
BRAILLE_DIGITS: dict[str, tuple[int, ...]] = {
    "1": (1,),
    "2": (1, 2),
    "3": (1, 4),
    "4": (1, 4, 5),
    "5": (1, 5),
    "6": (1, 2, 4),
    "7": (1, 2, 4, 5),
    "8": (1, 2, 5),
    "9": (2, 4),
    "0": (2, 4, 5),
}
BRAILLE_PUNCT: dict[str, tuple[int, ...]] = {
    ".": (2, 5, 6),
    ",": (2,),
    "-": (3, 6),
    "/": (3, 4),
    ":": (2, 5),
    ";": (2, 3),
    "!": (2, 3, 5),
    "?": (2, 3, 6),
    "'": (3,),
    "(": (2, 3, 5, 6),
    ")": (2, 3, 5, 6),
    "&": (1, 2, 3, 4, 6),
    " ": (),
}
BRAILLE_NUMBER_SIGN: tuple[int, ...] = (3, 4, 5, 6)
BRAILLE_DOT_SPACING = 2.3  # Intra-cell center-to-center (mm)
BRAILLE_CELL_PITCH = 6.1  # Inter-cell center-to-center (mm)


def text_to_braille_cells(text: str) -> list[tuple[int, ...]]:
    """Convert text into Grade 1 6-dot Braille cells, adding the number indicator before digit runs."""
    cells: list[tuple[int, ...]] = []
    in_number = False
    for ch in text:
        low = ch.lower()
        if ch.isdecimal():
            if not in_number:
                cells.append(BRAILLE_NUMBER_SIGN)
                in_number = True
            cells.append(BRAILLE_DIGITS[str(int(ch))])
        elif low in BRAILLE_ALPHA:
            in_number = False
            cells.append(BRAILLE_ALPHA[low])
        elif ch in BRAILLE_PUNCT:
            # Decimal point or hyphen stays inside number mode only for dot/comma
            if ch not in (".", ","):
                in_number = False
            cells.append(BRAILLE_PUNCT[ch])
        else:
            in_number = False
    return cells


def braille_cells_to_unicode(cells: list[tuple[int, ...]]) -> str:
    """Render Braille dot cells as Unicode Braille patterns for quick UI preview."""
    out: list[str] = []
    for dots in cells:
        mask = 0
        for d in dots:
            mask |= 1 << (d - 1)
        out.append(chr(0x2800 + mask))
    return "".join(out)


def measure_braille_bbox(
    cells: list[tuple[int, ...]],
    dot_diameter: float,
) -> tuple[float, float]:
    """Return (width, height) in mm of a single-line Braille string."""
    if not cells:
        return 0.0, 0.0
    width = (len(cells) - 1) * BRAILLE_CELL_PITCH + BRAILLE_DOT_SPACING + dot_diameter
    height = 2.0 * BRAILLE_DOT_SPACING + dot_diameter
    return width, height


def build_braille_compound(
    cells: list[tuple[int, ...]],
    center_y: float,
    z_base: float,
    dot_diameter: float,
    dot_height: float,
) -> Compound | None:
    """Build domed tactile Braille dots centered horizontally at X=0 and vertically at center_y."""
    if not cells:
        return None
    dot_r = max(0.3, dot_diameter / 2.0)
    dot_h = max(0.2, dot_height)

    with BuildPart() as d_part:
        with BuildSketch(Plane.XY):
            Circle(dot_r)
        extrude(amount=dot_h)
        fillet_r = min(dot_r * 0.85, dot_h * 0.85)
        if fillet_r > 0.05:
            try:
                top_edges = [e for e in d_part.edges() if abs(e.center().Z - dot_h) < 1e-3]
                if top_edges:
                    fillet(top_edges, radius=fillet_r)
            except Exception:
                pass
    dot_solid = d_part.part

    # Span from center of first dot column to center of last dot column
    span_x = (len(cells) - 1) * BRAILLE_CELL_PITCH + BRAILLE_DOT_SPACING
    start_x = -span_x / 2.0
    top_y = center_y + BRAILLE_DOT_SPACING

    # Dot position offsets relative to (cell_x, top_y)
    offsets: dict[int, tuple[float, float]] = {
        1: (0.0, 0.0),
        2: (0.0, -BRAILLE_DOT_SPACING),
        3: (0.0, -2.0 * BRAILLE_DOT_SPACING),
        4: (BRAILLE_DOT_SPACING, 0.0),
        5: (BRAILLE_DOT_SPACING, -BRAILLE_DOT_SPACING),
        6: (BRAILLE_DOT_SPACING, -2.0 * BRAILLE_DOT_SPACING),
    }

    solids = []
    for idx, cell in enumerate(cells):
        cell_x = start_x + idx * BRAILLE_CELL_PITCH
        for d in cell:
            ox, oy = offsets[d]
            solids.append(dot_solid.moved(Location((cell_x + ox, top_y + oy, z_base))))

    return Compound(solids) if solids else None

# ---------------------------------------------------------
# Helper: Label Generation & Plate Layout
# ---------------------------------------------------------
def build_room_labels(
    prefix: str,
    suffix: str,
    start_num: int,
    end_num: int,
    step: int,
    zero_pad: int,
) -> list[str]:
    """Generate sequential room number labels with optional prefix, suffix, and zero-padding."""
    if step <= 0:
        step = 1
    if end_num >= start_num:
        nums = range(start_num, end_num + 1, step)
    else:
        nums = range(start_num, end_num - 1, -step)

    labels: list[str] = []
    for n in nums:
        num_str = f"{n:0{zero_pad}d}" if zero_pad > 0 else str(n)
        labels.append(f"{prefix}{num_str}{suffix}")
    return labels


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "lamacoid"


def compute_grid_positions(
    sizes: list[tuple[float, float]],
    plate_w: float,
    spacing: float,
    columns_mode: str,
    manual_cols: int,
) -> tuple[list[tuple[float, float]], float, float, int]:
    """
    Arrange tags in rows centered at (0, 0) for a build plate.
    Returns (positions, total_width, total_height, num_cols).
    """
    count = len(sizes)
    if count == 0:
        return [], 0.0, 0.0, 0

    if columns_mode == "Manual" and manual_cols > 0:
        cols = min(manual_cols, count)
    else:
        # Auto-fit based on maximum tag width so columns stay cleanly aligned
        max_w = max(w for w, _ in sizes)
        cols = max(1, int((plate_w + spacing) // (max_w + spacing)))
        cols = min(cols, count)

    rows = math.ceil(count / cols)
    col_widths = [0.0] * cols
    row_heights = [0.0] * rows

    for idx, (w, h) in enumerate(sizes):
        r = idx // cols
        c = idx % cols
        col_widths[c] = max(col_widths[c], w)
        row_heights[r] = max(row_heights[r], h)

    total_w = sum(col_widths) + spacing * (cols - 1)
    total_h = sum(row_heights) + spacing * (rows - 1)

    # X centers for each column (left to right)
    col_centers_x: list[float] = []
    cur_x = -total_w / 2.0
    for cw in col_widths:
        col_centers_x.append(cur_x + cw / 2.0)
        cur_x += cw + spacing

    # Y centers for each row (top to bottom so row 0 is at the back/top)
    row_centers_y: list[float] = []
    cur_y = total_h / 2.0
    for rh in row_heights:
        row_centers_y.append(cur_y - rh / 2.0)
        cur_y -= rh + spacing

    positions: list[tuple[float, float]] = []
    for idx in range(count):
        r = idx // cols
        c = idx % cols
        positions.append((col_centers_x[c], row_centers_y[r]))

    return positions, total_w, total_h, cols


# ---------------------------------------------------------
# Helper: Geometry Generation (Cached)
# ---------------------------------------------------------
def _part_to_stl_bytes(part: Any) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tf:
        tmp_path = tf.name
    try:
        export_stl(part, tmp_path, tolerance=0.05, angular_tolerance=0.2)
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _measure_text_sketch(
    text_str: str,
    font_name: str,
    font_size: float,
    text_align: str = "Center",
    line_spacing: float = 1.25,
) -> tuple[Any, float, float]:
    """
    Build a 2D text sketch supporting single-line and multi-line text (split on '\\n')
    with Left, Center, or Right horizontal justification.
    Returns (sketch_or_compound, total_width, total_height).
    """
    raw_lines = [ln.rstrip("\r") for ln in text_str.split("\n")]
    # Single-line fast path
    if len(raw_lines) <= 1:
        single = raw_lines[0] if raw_lines and raw_lines[0].strip() else " "
        with BuildSketch() as text_sketch:
            Text(
                single,
                font_size=font_size,
                font=font_name,
                align=(Align.CENTER, Align.CENTER),
            )
        bbox = text_sketch.sketch.bounding_box()
        return text_sketch.sketch, float(bbox.max.X - bbox.min.X), float(bbox.max.Y - bbox.min.Y)

    # Multi-line path: measure each non-empty line, then align & stack top-to-bottom
    measured: list[tuple[Any | None, float, float]] = []
    max_w = 0.0
    max_h = 0.0
    for ln in raw_lines:
        if not ln.strip():
            measured.append((None, 0.0, 0.0))
            continue
        with BuildSketch() as ls:
            Text(
                ln,
                font_size=font_size,
                font=font_name,
                align=(Align.CENTER, Align.CENTER),
            )
        bb = ls.sketch.bounding_box()
        lw = float(bb.max.X - bb.min.X)
        lh = float(bb.max.Y - bb.min.Y)
        measured.append((ls.sketch, lw, lh))
        max_w = max(max_w, lw)
        max_h = max(max_h, lh)

    if max_h <= 1e-4:
        with BuildSketch() as empty_sketch:
            Text(" ", font_size=font_size, font=font_name, align=(Align.CENTER, Align.CENTER))
        return empty_sketch.sketch, 0.0, 0.0

    line_step = max_h * max(0.8, float(line_spacing))
    n = len(measured)
    total_h = (n - 1) * line_step + max_h
    top_center_y = (total_h / 2.0) - (max_h / 2.0)

    placed_lines: list[Any] = []
    for idx, (sk, lw, _) in enumerate(measured):
        if sk is None:
            continue
        if text_align == "Left":
            x_off = (-max_w / 2.0) + (lw / 2.0)
        elif text_align == "Right":
            x_off = (max_w / 2.0) - (lw / 2.0)
        else:  # Center
            x_off = 0.0
        y_off = top_center_y - idx * line_step
        placed_lines.append(sk.moved(Location((x_off, y_off, 0.0))))

    if not placed_lines:
        with BuildSketch() as empty_sketch:
            Text(" ", font_size=font_size, font=font_name, align=(Align.CENTER, Align.CENTER))
        return empty_sketch.sketch, 0.0, 0.0

    combined = Compound(placed_lines)
    bb = combined.bounding_box()
    return combined, float(bb.max.X - bb.min.X), float(bb.max.Y - bb.min.Y)


def _compute_tag_dimensions(
    txt_w: float,
    txt_h: float,
    sizing_mode: str,
    fixed_width: float,
    fixed_height: float,
    margin_x: float,
    margin_y: float,
) -> tuple[float, float]:
    if sizing_mode == "Auto (text + margins)":
        w = txt_w + (margin_x * 2.0)
        h = txt_h + (margin_y * 2.0)
    elif sizing_mode == "Fixed width":
        w = fixed_width
        h = txt_h + (margin_y * 2.0)
    elif sizing_mode == "Fixed height":
        w = txt_w + (margin_x * 2.0)
        h = fixed_height
    else:  # Fixed both
        w = fixed_width
        h = fixed_height
    return max(w, 10.0), max(h, 10.0)


class MountingHoles(NamedTuple):
    count: int
    diameter: float
    from_edge: bool
    horizontal: float
    vertical: float = 0.0

    def centers(self, width: float, height: float) -> list[tuple[float, float]]:
        """Resolve the symmetric pattern on this sign after batch sizing."""
        x = width / 2 - self.horizontal if self.from_edge else self.horizontal / 2
        y = 0.0
        if self.count == 4:
            y = height / 2 - self.vertical if self.from_edge else self.vertical / 2
        if self.count not in (2, 4) or self.diameter <= 0:
            raise ValueError("Choose two or four holes and a positive diameter.")
        if 2 * x <= self.diameter or (self.count == 4 and 2 * y <= self.diameter):
            raise ValueError("Holes overlap. Increase center spacing, decrease edge distances, or use smaller holes.")
        rows = (-y, y) if self.count == 4 else (0.0,)
        return [(column, row) for row in rows for column in (-x, x)]


def sign_edge_radii(
    width: float, height: float, roundness: float, thickness: float, bevel: float,
) -> tuple[float, float]:
    corner = min(width, height) * 0.49 * max(0.0, min(1.0, roundness))
    inset = min(bevel, thickness * 0.45)
    if corner > 1e-4:
        inset = min(inset, corner * 0.9)
    return corner, inset if inset > 0.05 else 0.0


def _build_single_tag(
    text_sketch: Any,
    txt_h: float,
    w: float,
    h: float,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
    roundness: float,
    braille_cells: list[tuple[int, ...]] | None = None,
    braille_position: str = "Below text",
    braille_dot_diameter: float = 1.5,
    braille_dot_height: float = 0.7,
    braille_gap: float = 4.5,
    mounting: MountingHoles | None = None,
    label: str = "",
) -> tuple[bytes, bytes | None]:
    corner_r, safe_r = sign_edge_radii(w, h, roundness, base_thickness, bevel_radius if use_bevel else 0)

    # Position printed text and Braille cleanly when Braille is enabled
    text_y_offset = 0.0
    braille_center_y = 0.0
    has_braille = bool(braille_cells)
    if has_braille and braille_cells is not None:
        _, br_h = measure_braille_bbox(braille_cells, braille_dot_diameter)
        combo_h = txt_h + braille_gap + br_h
        if braille_position == "Below text":
            text_y_offset = (combo_h / 2.0) - (txt_h / 2.0)
            braille_center_y = -(combo_h / 2.0) + (br_h / 2.0)
        else:  # Above text
            text_y_offset = -(combo_h / 2.0) + (txt_h / 2.0)
            braille_center_y = (combo_h / 2.0) - (br_h / 2.0)

    placed_text = (
        text_sketch.moved(Location((0.0, text_y_offset, 0.0)))
        if abs(text_y_offset) > 1e-4
        else text_sketch
    )

    centers = mounting.centers(w, h) if mounting else []
    if mounting:
        # Distance from a hole center to the rounded rectangle's outer boundary.
        x, y = centers[-1]
        dx = x - (w / 2 - corner_r)
        dy = y - (h / 2 - corner_r)
        clearance = corner_r - math.hypot(max(dx, 0), max(dy, 0)) - min(max(dx, dy), 0)
        if clearance <= mounting.diameter / 2 + safe_r:
            raise ValueError(f"Holes reach the edge or bevel on '{label}'. Move them inward or reduce the diameter, rounding, or bevel.")
        if any(placed_text.distance_to((x, y, 0)) <= mounting.diameter / 2 for x, y in centers):
            raise ValueError(f"A hole touches the lettering on '{label}'. Move the holes outward or reduce the font size.")

    with BuildPart() as base_part:
        with BuildSketch(Plane.XY):
            if corner_r <= 1e-4:
                Rectangle(w, h)
            else:
                RectangleRounded(w, h, radius=corner_r)
        extrude(amount=base_thickness)

        # Apply bevel / fillet to top edges (works for both sharp and rounded corners)
        if safe_r > 0.05:
            try:
                top_edges = [
                    e
                    for e in base_part.edges()
                    if abs(e.center().Z - base_thickness) < 1e-3
                ]
                if top_edges:
                    fillet(top_edges, radius=safe_r)
            except Exception:
                pass

    final_base = base_part.part
    if mounting:
        # Drill before splitting a layered sign so both colors have through-holes.
        with BuildPart() as drills:
            with BuildSketch(Plane.XY.offset(-0.2)):
                with Locations(*centers):
                    Circle(mounting.diameter / 2)
            extrude(amount=base_thickness + 0.4)
        final_base = final_base - drills.part
    final_text = None

    if text_style == STYLE_EMBOSSED:
        with BuildPart() as text_part:
            with BuildSketch(Plane.XY.offset(base_thickness)):
                insert(placed_text)
            extrude(amount=text_depth)
        final_text = text_part.part

    elif text_style == STYLE_DEBOSSED:
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        # Overshoot above top face so boolean cut is clean with zero coplanar outline
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        if deboss_inlay:
            inlay_h = min(deboss_inlay_height, max(0.1, actual_depth - 0.2))
            if inlay_h > 0.05:
                with BuildPart() as inlay_part:
                    with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                        insert(placed_text)
                    extrude(amount=inlay_h)
                final_text = inlay_part.part

    elif text_style == STYLE_LAYERED:
        # Classic two-ply lamacoid:
        # - Solid under-layer (Z = 0 .. split_z) in text color (AMS slot 2)
        # - Top face layer (Z = split_z .. base_thickness) in base color (AMS slot 1)
        #   with the text cleanly cut through so the solid under-layer shows through
        #   every curve and tiny dot (like lowercase 'i') with zero gaps!
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        split_z = base_thickness - actual_depth

        with BuildPart() as core_cutter:
            with BuildSketch(Plane.XY.offset(split_z)):
                Rectangle(w + 10.0, h + 10.0)
            extrude(amount=actual_depth + 1.0)
        with BuildPart() as top_cutter:
            with BuildSketch(Plane.XY.offset(-1.0)):
                Rectangle(w + 10.0, h + 10.0)
            extrude(amount=split_z + 1.0)
        with BuildPart() as text_cut:
            with BuildSketch(Plane.XY.offset(split_z - 0.1)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.3)

        under_part = final_base - core_cutter.part
        top_part = (final_base - top_cutter.part) - text_cut.part
        final_base = top_part
        final_text = under_part

    else:  # STYLE_FLUSH
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        with BuildPart() as inlay_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth)
        final_text = inlay_part.part

    # Always add tactile raised Braille dots to the text color layer (AMS slot 2)
    if has_braille and braille_cells is not None:
        braille_comp = build_braille_compound(
            cells=braille_cells,
            center_y=braille_center_y,
            z_base=base_thickness,
            dot_diameter=braille_dot_diameter,
            dot_height=braille_dot_height,
        )
        if braille_comp is not None:
            if mounting and any(
                braille_comp.distance_to((x, y, base_thickness)) <= mounting.diameter / 2
                for x, y in centers
            ):
                raise ValueError(f"A hole touches a Braille dot on '{label}'. Move the holes or increase the sign margins.")
            if final_text is None:
                final_text = braille_comp
            else:
                final_text = Compound([final_text, braille_comp])

    base_stl = _part_to_stl_bytes(final_base)
    text_stl = _part_to_stl_bytes(final_text) if final_text is not None else None
    return base_stl, text_stl


@st.cache_data(ttl=600, show_spinner=False)
def generate_plate_items(
    labels: tuple[str, ...],
    font_name: str,
    font_size: float,
    sizing_mode: str,
    fixed_width: float,
    fixed_height: float,
    margin_x: float,
    margin_y: float,
    uniform_size: bool,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
    roundness: float,
    plate_w: float,
    plate_h: float,
    spacing: float,
    columns_mode: str,
    manual_cols: int,
    add_braille: bool = False,
    braille_position: str = "Below text",
    braille_dot_diameter: float = 1.5,
    braille_dot_height: float = 0.7,
    braille_gap: float = 4.5,
    text_align: str = "Center",
    line_spacing: float = 1.25,
    mounting: MountingHoles | None = None,
) -> dict[str, Any]:
    """Generate all lamacoid STL meshes and their grid layout on a single build plate."""
    sketches: list[tuple[str, Any, float, float, list[tuple[int, ...]]]] = []
    raw_sizes: list[tuple[float, float]] = []

    for label in labels:
        safe_label = label if label.strip() else " "
        sketch, tw, th = _measure_text_sketch(
            safe_label,
            font_name,
            font_size,
            text_align=text_align,
            line_spacing=line_spacing,
        )
        br_cells = text_to_braille_cells(label.replace("\n", " ")) if add_braille else []
        br_w, br_h = measure_braille_bbox(br_cells, braille_dot_diameter) if br_cells else (0.0, 0.0)
        eff_w = max(tw, br_w)
        eff_h = th + (braille_gap + br_h if br_cells else 0.0)
        w, h = _compute_tag_dimensions(
            eff_w, eff_h, sizing_mode, fixed_width, fixed_height, margin_x, margin_y
        )
        sketches.append((label, sketch, tw, th, br_cells))
        raw_sizes.append((w, h))

    if uniform_size and raw_sizes:
        max_w = max(w for w, _ in raw_sizes)
        max_h = max(h for _, h in raw_sizes)
        final_sizes = [(max_w, max_h) for _ in raw_sizes]
    else:
        final_sizes = raw_sizes

    positions, total_w, total_h, cols = compute_grid_positions(
        final_sizes, plate_w, spacing, columns_mode, manual_cols
    )

    items: list[dict[str, Any]] = []
    overflow_issues: list[dict[str, Any]] = []
    for idx, ((label, sketch, tw, th, br_cells), (w, h), (tx, ty)) in enumerate(
        zip(sketches, final_sizes, positions)
    ):
        br_w, br_h = (
            measure_braille_bbox(br_cells, braille_dot_diameter)
            if (add_braille and br_cells)
            else (0.0, 0.0)
        )
        content_w = max(tw, br_w)
        content_h = th + (braille_gap + br_h if (add_braille and br_cells) else 0.0)

        # Compute actual bevel inset so we can flag text spilling onto the bevel
        _, bevel_inset = sign_edge_radii(w, h, roundness, base_thickness, bevel_radius if use_bevel else 0)

        if content_w > w + 0.05 or content_h > h + 0.05:
            overflow_issues.append(
                {
                    "label": label,
                    "severity": "error",
                    "content_w": content_w,
                    "content_h": content_h,
                    "base_w": w,
                    "base_h": h,
                    "braille_wider": br_w > w + 0.05,
                }
            )
        elif bevel_inset > 0.05 and (
            content_w > (w - 2.0 * bevel_inset) + 0.05
            or content_h > (h - 2.0 * bevel_inset) + 0.05
        ):
            overflow_issues.append(
                {
                    "label": label,
                    "severity": "warning",
                    "content_w": content_w,
                    "content_h": content_h,
                    "base_w": w,
                    "base_h": h,
                    "usable_w": max(0.0, w - 2.0 * bevel_inset),
                    "usable_h": max(0.0, h - 2.0 * bevel_inset),
                    "braille_wider": br_w > (w - 2.0 * bevel_inset) + 0.05,
                }
            )

        base_stl, text_stl = _build_single_tag(
            text_sketch=sketch,
            txt_h=th,
            w=w,
            h=h,
            base_thickness=base_thickness,
            text_depth=text_depth,
            text_style=text_style,
            deboss_inlay=deboss_inlay,
            deboss_inlay_height=deboss_inlay_height,
            use_bevel=use_bevel,
            bevel_radius=bevel_radius,
            roundness=roundness,
            braille_cells=br_cells if add_braille else None,
            braille_position=braille_position,
            braille_dot_diameter=braille_dot_diameter,
            braille_dot_height=braille_dot_height,
            braille_gap=braille_gap,
            mounting=mounting,
            label=label,
        )
        items.append(
            {
                "index": idx,
                "label": label,
                "w": w,
                "h": h,
                "tx": tx,
                "ty": ty,
                "base_stl": base_stl,
                "text_stl": text_stl,
            }
        )

    raised_text = text_depth if text_style == STYLE_EMBOSSED else 0.0
    raised_braille = braille_dot_height if add_braille else 0.0
    total_z = base_thickness + max(raised_text, raised_braille)
    fits_plate = (total_w <= plate_w + 1e-3) and (total_h <= plate_h + 1e-3)

    return {
        "items": items,
        "total_w": total_w,
        "total_h": total_h,
        "total_z": total_z,
        "plate_w": plate_w,
        "plate_h": plate_h,
        "cols": cols,
        "fits_plate": fits_plate,
        "overflow_issues": overflow_issues,
    }


# ---------------------------------------------------------
# Helper: Bambu Studio / OrcaSlicer / PrusaSlicer 3MF Export
# ---------------------------------------------------------
def _normalize_hex_rgb(h: str) -> str:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return "#" + h[:6].upper()


def _mesh_to_3mf_xml(mesh: trimesh.Trimesh) -> str:
    verts = "".join(
        f'<vertex x="{v[0]:.4f}" y="{v[1]:.4f}" z="{v[2]:.4f}"/>'
        for v in mesh.vertices
    )
    tris = "".join(
        f'<triangle v1="{int(t[0])}" v2="{int(t[1])}" v3="{int(t[2])}"/>'
        for t in mesh.faces
    )
    return f"<mesh><vertices>{verts}</vertices><triangles>{tris}</triangles></mesh>"


def create_bambu_3mf(
    items: list[dict[str, Any]],
    base_hex: str,
    text_hex: str,
) -> bytes:
    """
    Build a multi-color, multi-object 3MF archive compatible with:
    - Bambu Studio & OrcaSlicer (via Metadata/model_settings.config extruder mapping
      + Metadata/project_settings.config filament_colour/filament_type)
    - PrusaSlicer & standard 3MF viewers (via <basematerials> pid/pindex + RGBA colors)
    Each lamacoid tag is exported as a grouped assembly object so its base and text
    stay locked together at the exact Z height on the build plate.
    """
    base_rgb = _normalize_hex_rgb(base_hex)
    text_rgb = _normalize_hex_rgb(text_hex)
    has_text_layer = any(item["text_stl"] is not None for item in items)

    resources_xml: list[str] = [
        '    <basematerials id="1">',
        f'      <base name="Base_Filament" displaycolor="{base_rgb}FF"/>',
    ]
    if has_text_layer:
        resources_xml.append(
            f'      <base name="Text_Filament" displaycolor="{text_rgb}FF"/>'
        )
    resources_xml.append("    </basematerials>")

    build_items_xml: list[str] = []
    model_settings_objects: list[str] = []
    plate_instances: list[str] = []

    next_id = 2
    for item in items:
        safe_label = escape(sanitize_filename(item["label"]))
        tx = item["tx"]
        ty = item["ty"]

        base_mesh = trimesh.load(io.BytesIO(item["base_stl"]), file_type="stl")
        base_id = next_id
        next_id += 1
        resources_xml.append(
            f'    <object id="{base_id}" type="model" name="{safe_label}_Base" pid="1" pindex="0">'
            f"{_mesh_to_3mf_xml(base_mesh)}"
            "</object>"
        )

        text_id: int | None = None
        if item["text_stl"] is not None:
            text_mesh = trimesh.load(io.BytesIO(item["text_stl"]), file_type="stl")
            text_id = next_id
            next_id += 1
            resources_xml.append(
                f'    <object id="{text_id}" type="model" name="{safe_label}_Text" pid="1" pindex="1">'
                f"{_mesh_to_3mf_xml(text_mesh)}"
                "</object>"
            )

        assy_id = next_id
        next_id += 1
        components = [f'        <component objectid="{base_id}"/>']
        if text_id is not None:
            components.append(f'        <component objectid="{text_id}"/>')

        resources_xml.append(
            f'    <object id="{assy_id}" type="model" name="Lamacoid_{safe_label}">\n'
            "      <components>\n"
            + "\n".join(components)
            + "\n      </components>\n"
            "    </object>"
        )

        # Build item transform places each tag on the build plate in XY, Z=0
        build_items_xml.append(
            f'    <item objectid="{assy_id}" transform="1 0 0 0 1 0 0 0 1 {tx:.4f} {ty:.4f} 0"/>'
        )

        parts_xml = [
            f'    <part id="{base_id}" subtype="normal_part">\n'
            f'      <metadata key="name" value="{safe_label}_Base"/>\n'
            '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
            '      <metadata key="extruder" value="1"/>\n'
            "    </part>"
        ]
        if text_id is not None:
            parts_xml.append(
                f'    <part id="{text_id}" subtype="normal_part">\n'
                f'      <metadata key="name" value="{safe_label}_Text"/>\n'
                '      <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>\n'
                '      <metadata key="extruder" value="2"/>\n'
                "    </part>"
            )

        model_settings_objects.append(
            f'  <object id="{assy_id}">\n'
            f'    <metadata key="name" value="Lamacoid_{safe_label}"/>\n'
            '    <metadata key="extruder" value="1"/>\n'
            + "\n".join(parts_xml)
            + "\n  </object>"
        )

        plate_instances.append(
            "    <model_instance>\n"
            f'      <metadata key="object_id" value="{assy_id}"/>\n'
            '      <metadata key="instance_id" value="0"/>\n'
            "    </model_instance>"
        )

    ns = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{ns}">\n'
        "  <resources>\n"
        + "\n".join(resources_xml)
        + "\n  </resources>\n"
        "  <build>\n"
        + "\n".join(build_items_xml)
        + "\n  </build>\n"
        "</model>\n"
    )

    model_settings_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<config>\n"
        + "\n".join(model_settings_objects)
        + "\n  <plate>\n"
        '    <metadata key="plater_id" value="1"/>\n'
        '    <metadata key="plater_name" value="Lamacoids"/>\n'
        + "\n".join(plate_instances)
        + "\n  </plate>\n"
        "</config>\n"
    )

    if has_text_layer:
        project_settings = {
            "filament_type": ["PLA", "PLA"],
            "filament_colour": [base_rgb, text_rgb],
            "filament_settings_id": ["Generic PLA", "Generic PLA"],
        }
    else:
        project_settings = {
            "filament_type": ["PLA"],
            "filament_colour": [base_rgb],
            "filament_settings_id": ["Generic PLA"],
        }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
            '<Default Extension="config" ContentType="text/xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel" Target="/3D/3dmodel.model"/>'
            "</Relationships>",
        )
        zf.writestr("3D/3dmodel.model", model_xml)
        zf.writestr("Metadata/model_settings.config", model_settings_xml)
        zf.writestr("Metadata/project_settings.config", json.dumps(project_settings, indent=2))

    return buf.getvalue()


# ---------------------------------------------------------
# Helper: Self-Contained WebGL 3D Browser Preview
# ---------------------------------------------------------
class PreviewTooLarge(Exception):
    """The interactive preview would exceed the browser's memory or message budget."""


def _stl_to_flat_pos_norm_b64(
    stl_items: list[tuple[bytes, float, float]], budget: int,
) -> tuple[str, int]:
    """Stream flat-shaded float32 vertices into a lossless DEFLATE stream."""
    compressor = zlib.compressobj(level=3)
    compressed = bytearray()
    vertex_count = 0
    for stl_bytes, tx, ty in stl_items:
        # Our binary STLs store three consecutive vertices per triangle.
        # Skip topology processing and keep only one part in memory at a time.
        vertices = load_stl(io.BytesIO(stl_bytes)).get("vertices")
        if vertices is None:
            continue
        vertex_count += len(vertices)
        triangles = vertices.reshape(-1, 3, 3)
        for start in range(0, len(triangles), 65536):
            tris = triangles[start:start + 65536]
            normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            data = np.empty((len(tris), 3, 6), dtype="<f4")
            data[:, :, :3] = tris
            data[:, :, 0] += tx
            data[:, :, 1] += ty
            data[:, :, 3:] = normals[:, None, :]
            compressed.extend(compressor.compress(data))
            if len(compressed) * 4 > budget * 3:
                raise PreviewTooLarge

    if not vertex_count:
        return "", 0
    compressed.extend(compressor.flush())
    if 4 * ((len(compressed) + 2) // 3) > budget:
        raise PreviewTooLarge
    return base64.b64encode(compressed).decode("ascii"), vertex_count


def build_webgl_preview_html(
    items: list[dict[str, Any]],
    base_hex: str,
    text_hex: str,
    plate_w: float,
    plate_h: float,
    total_w: float,
    total_h: float,
    show_plate: bool,
) -> str:
    base_pairs = [(it["base_stl"], it["tx"], it["ty"]) for it in items]
    text_pairs = [
        (it["text_stl"], it["tx"], it["ty"]) for it in items if it["text_stl"] is not None
    ]

    # A binary STL uses 50 bytes per face, expanding to 72 bytes in WebGL.
    # Bound decoded buffers as well as the combined iframe message.
    if sum(len(part) for part, _, _ in base_pairs + text_pairs) > 175 * 1024**2:
        raise PreviewTooLarge
    budget = min(96 * 1024**2, st.get_option("server.maxMessageSize") * 1024**2 // 2)
    base_b64, base_vcount = _stl_to_flat_pos_norm_b64(base_pairs, budget)
    text_b64, text_vcount = _stl_to_flat_pos_norm_b64(text_pairs, budget - len(base_b64))

    # Frame camera comfortably around either the build plate or the models
    if show_plate:
        view_span = max(plate_w, plate_h, total_w, total_h, 40.0)
    else:
        view_span = max(total_w, total_h, 30.0)

    default_dist = view_span * 1.45

    def hex_to_rgb_f(h: str) -> list[float]:
        h = _normalize_hex_rgb(h).lstrip("#")
        return [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    base_rgb = hex_to_rgb_f(base_hex)
    text_rgb = hex_to_rgb_f(text_hex)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; overflow: hidden; background: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #e2e8f0; }}
  #wrap {{ position: relative; width: 100%; height: 100%; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  .toolbar {{
    position: absolute; top: 10px; right: 10px;
    display: flex; gap: 6px; z-index: 10;
  }}
  .toolbar button {{
    background: rgba(15, 23, 42, 0.78);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
    backdrop-filter: blur(4px);
  }}
  .toolbar button:hover {{ background: rgba(51, 65, 85, 0.9); border-color: rgba(226, 232, 240, 0.55); }}
  .toolbar button:focus-visible {{ outline: 2px solid #38bdf8; outline-offset: 2px; }}
  .hint {{
    position: absolute; bottom: 10px; left: 12px;
    font-size: 11px; color: rgba(226, 232, 240, 0.72);
    background: rgba(15, 23, 42, 0.65);
    padding: 4px 8px; border-radius: 6px;
    pointer-events: none;
  }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="glcanvas" aria-label="Interactive 3D model preview"></canvas>
  <div class="toolbar">
    <button type="button" id="btnIso">Iso</button>
    <button type="button" id="btnTop">Top</button>
    <button type="button" id="btnFront">Front</button>
    <button type="button" id="btnReset">Reset</button>
  </div>
  <div class="hint">Drag to rotate · Shift/Right-drag to pan · Scroll to zoom</div>
</div>
<script>
(async function() {{
  const canvas = document.getElementById('glcanvas');
  const gl = canvas.getContext('webgl', {{ antialias: true, alpha: false }});
  if (!gl) {{
    document.body.innerHTML = '<div style="padding:20px;color:#f87171;">WebGL is not available in this browser.</div>';
    return;
  }}

  const baseB64 = "{base_b64}";
  const baseCount = {base_vcount};
  const baseColor = {json.dumps(base_rgb)};
  const textB64 = "{text_b64}";
  const textCount = {text_vcount};
  const textColor = {json.dumps(text_rgb)};
  const showPlate = {"true" if show_plate else "false"};
  const plateW = {plate_w:.3f};
  const plateH = {plate_h:.3f};
  const defaultDist = {default_dist:.3f};

  async function decodeBuffer(b64) {{
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
    return createBuffer(new Float32Array(await new Response(stream).arrayBuffer()));
  }}

  const vsMesh = `
    attribute vec3 aPos;
    attribute vec3 aNorm;
    uniform mat4 uMVP;
    varying vec3 vNorm;
    void main() {{
      vNorm = aNorm;
      gl_Position = uMVP * vec4(aPos, 1.0);
    }}
  `;
  const fsMesh = `
    precision mediump float;
    uniform vec3 uColor;
    uniform vec3 uLight1;
    uniform vec3 uLight2;
    varying vec3 vNorm;
    void main() {{
      vec3 n = normalize(vNorm);
      float d1 = max(dot(n, normalize(uLight1)), 0.0);
      float d2 = max(dot(n, normalize(uLight2)), 0.0);
      // Slight two-sided fallback in case any winding flips
      float d1b = max(dot(-n, normalize(uLight1)), 0.0) * 0.35;
      float ambient = 0.38;
      float lum = min(1.15, ambient + d1 * 0.58 + d2 * 0.25 + d1b);
      vec3 col = uColor * lum;
      gl_FragColor = vec4(col, 1.0);
    }}
  `;
  const vsLine = `
    attribute vec3 aPos;
    uniform mat4 uMVP;
    void main() {{
      gl_Position = uMVP * vec4(aPos, 1.0);
    }}
  `;
  const fsLine = `
    precision mediump float;
    uniform vec4 uColor;
    void main() {{
      gl_FragColor = uColor;
    }}
  `;

  function compile(type, src) {{
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    return s;
  }}
  function makeProgram(vs, fs) {{
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    return p;
  }}

  const progMesh = makeProgram(vsMesh, fsMesh);
  const progLine = makeProgram(vsLine, fsLine);

  function createBuffer(data) {{
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    return buf;
  }}

  const baseBuf = baseCount > 0 ? await decodeBuffer(baseB64) : null;
  const textBuf = textCount > 0 ? await decodeBuffer(textB64) : null;

  // Build plate grid lines
  const gridVerts = [];
  if (showPlate) {{
    const hw = plateW / 2, hh = plateH / 2;
    const step = 10;
    for (let x = -hw; x <= hw + 0.01; x += step) {{
      gridVerts.push(x, -hh, -0.02, x, hh, -0.02);
    }}
    for (let y = -hh; y <= hh + 0.01; y += step) {{
      gridVerts.push(-hw, y, -0.02, hw, y, -0.02);
    }}
  }}
  const gridArr = new Float32Array(gridVerts);
  const gridBuf = gridArr.length > 0 ? createBuffer(gridArr) : null;

  // Build plate border
  const borderVerts = [];
  if (showPlate) {{
    const hw = plateW / 2, hh = plateH / 2;
    borderVerts.push(
      -hw, -hh, -0.01,  hw, -hh, -0.01,
       hw, -hh, -0.01,  hw,  hh, -0.01,
       hw,  hh, -0.01, -hw,  hh, -0.01,
      -hw,  hh, -0.01, -hw, -hh, -0.01
    );
  }}
  const borderArr = new Float32Array(borderVerts);
  const borderBuf = borderArr.length > 0 ? createBuffer(borderArr) : null;

  // Camera state (Z-up coordinates matching build123d & Bambu Studio)
  let yaw = -Math.PI / 4;
  let pitch = 0.85;
  let dist = defaultDist;
  let targetX = 0, targetY = 0, targetZ = 1.5;

  function mat4Perspective(fovy, aspect, near, far) {{
    const f = 1.0 / Math.tan(fovy / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, (2 * far * near) * nf, 0
    ]);
  }}

  function mat4LookAt(eye, center, up) {{
    let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1
    ]);
  }}

  function mat4Mul(a, b) {{
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {{
      for (let r = 0; r < 4; r++) {{
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }}
    }}
    return out;
  }}

  function resize() {{
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {{
      canvas.width = w;
      canvas.height = h;
    }}
    gl.viewport(0, 0, w, h);
  }}

  function render() {{
    resize();
    gl.clearColor(0.09, 0.12, 0.18, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const eye = [
      targetX + dist * cp * cy,
      targetY + dist * cp * sy,
      targetZ + dist * sp
    ];
    const up = pitch > 1.54 ? [-cy, -sy, 0] : [0, 0, 1];
    const aspect = canvas.width / Math.max(1, canvas.height);
    const proj = mat4Perspective(40 * Math.PI / 180, aspect, 0.5, defaultDist * 10);
    const view = mat4LookAt(eye, [targetX, targetY, targetZ], up);
    const mvp = mat4Mul(proj, view);

    // Draw build plate grid & border
    if (gridBuf || borderBuf) {{
      gl.useProgram(progLine);
      const locMVP = gl.getUniformLocation(progLine, 'uMVP');
      const locCol = gl.getUniformLocation(progLine, 'uColor');
      const locPos = gl.getAttribLocation(progLine, 'aPos');
      gl.uniformMatrix4fv(locMVP, false, mvp);
      gl.enableVertexAttribArray(locPos);

      if (gridBuf) {{
        gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
        gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
        gl.uniform4f(locCol, 0.32, 0.40, 0.52, 0.55);
        gl.drawArrays(gl.LINES, 0, gridArr.length / 3);
      }}
      if (borderBuf) {{
        gl.bindBuffer(gl.ARRAY_BUFFER, borderBuf);
        gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);
        gl.uniform4f(locCol, 0.56, 0.72, 0.90, 0.95);
        gl.drawArrays(gl.LINES, 0, borderArr.length / 3);
      }}
    }}

    // Draw meshes
    gl.useProgram(progMesh);
    const locMVP = gl.getUniformLocation(progMesh, 'uMVP');
    const locCol = gl.getUniformLocation(progMesh, 'uColor');
    const locL1 = gl.getUniformLocation(progMesh, 'uLight1');
    const locL2 = gl.getUniformLocation(progMesh, 'uLight2');
    const locPos = gl.getAttribLocation(progMesh, 'aPos');
    const locNorm = gl.getAttribLocation(progMesh, 'aNorm');
    gl.uniformMatrix4fv(locMVP, false, mvp);
    gl.uniform3f(locL1, 0.55, -0.65, 1.0);
    gl.uniform3f(locL2, -0.6, 0.5, 0.45);
    gl.enableVertexAttribArray(locPos);
    gl.enableVertexAttribArray(locNorm);

    function drawMesh(buf, count, col) {{
      if (!buf || count === 0) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(locNorm, 3, gl.FLOAT, false, 24, 12);
      gl.uniform3f(locCol, col[0], col[1], col[2]);
      gl.drawArrays(gl.TRIANGLES, 0, count);
    }}

    drawMesh(baseBuf, baseCount, baseColor);
    drawMesh(textBuf, textCount, textColor);
  }}

  // Mouse & touch controls
  let dragging = false;
  let panMode = false;
  let lastX = 0, lastY = 0;

  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('pointerdown', e => {{
    dragging = true;
    panMode = (e.button === 2 || e.shiftKey);
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
  }});
  canvas.addEventListener('pointermove', e => {{
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    if (panMode) {{
      const scale = dist * 0.0014;
      const rx = -Math.sin(yaw), ry = Math.cos(yaw);
      targetX -= dx * scale * rx;
      targetY -= dx * scale * ry;
      targetZ += dy * scale;
    }} else {{
      yaw -= dx * 0.008;
      pitch = Math.max(0.08, Math.min(1.56, pitch + dy * 0.008));
    }}
    render();
  }});
  canvas.addEventListener('pointerup', () => {{ dragging = false; }});
  canvas.addEventListener('pointercancel', () => {{ dragging = false; }});
  canvas.addEventListener('wheel', e => {{
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.12 : 0.89;
    dist = Math.max(15, Math.min(defaultDist * 5, dist * factor));
    render();
  }}, {{ passive: false }});

  document.getElementById('btnIso').onclick = () => {{ yaw = -Math.PI / 4; pitch = 0.85; dist = defaultDist; targetX = 0; targetY = 0; targetZ = 1.5; render(); }};
  document.getElementById('btnTop').onclick = () => {{ yaw = -Math.PI / 2; pitch = 1.56; dist = defaultDist * 0.95; targetX = 0; targetY = 0; targetZ = 0; render(); }};
  document.getElementById('btnFront').onclick = () => {{ yaw = -Math.PI / 2; pitch = 0.14; dist = defaultDist; targetX = 0; targetY = 0; targetZ = 2; render(); }};
  document.getElementById('btnReset').onclick = () => {{ yaw = -Math.PI / 4; pitch = 0.85; dist = defaultDist; targetX = 0; targetY = 0; targetZ = 1.5; render(); }};

  window.addEventListener('resize', render);
  render();
}})().catch(error => {{
  console.error(error);
  document.body.textContent = 'Preview unavailable. Try a current browser or a smaller batch. You can still export the 3MF.';
}});
</script>
</body>
</html>"""


def render_plate_preview(
    plate: dict[str, Any], base_color: str, text_color: str, show_plate: bool, *, key: str,
) -> None:
    items = plate["items"]

    def preview(parts: list[dict[str, Any]], width: float, height: float) -> str:
        return build_webgl_preview_html(
            parts, base_color, text_color, plate["plate_w"], plate["plate_h"],
            width, height, show_plate,
        )

    try:
        html = preview(items, plate["total_w"], plate["total_h"])
    except PreviewTooLarge:
        html = None
        if len(items) > 1:
            st.info("This batch is too large to preview all at once. The 3MF still includes every item.")
            index = st.selectbox(
                "Preview one item", range(len(items)), key=f"{key}_preview_index",
                format_func=lambda i: f"{i + 1} · {items[i]['label']}",
            )
            item = items[index or 0]
            try:
                html = preview([dict(item, tx=0, ty=0)], item["w"], item["h"])
            except PreviewTooLarge:
                pass
    if html is None:
        st.info("This model is too large for the interactive preview. You can still export the 3MF.")
    else:
        st.iframe(html, height=440, alt="Interactive 3D preview of the generated models")


# ---------------------------------------------------------
# Helper: Round Valve Tag Geometry (No Braille, with Hole)
# ---------------------------------------------------------
def _check_valve_text_fit(
    txt_w: float,
    txt_h: float,
    text_y: float,
    diameter: float,
    hole_y: float,
    hole_d: float,
    bevel_inset: float,
) -> tuple[str | None, str]:
    """
    Check whether the 4 corners of the text bounding box fit inside the circular
    valve tag (accounting for bevel inset) and clear the hanging hole.
    Returns (severity, reason) where severity is None, 'warning', or 'error'.
    """
    outer_r = diameter / 2.0
    usable_r = max(0.0, outer_r - bevel_inset)
    hw, hh = txt_w / 2.0, txt_h / 2.0
    corners = [
        (-hw, text_y - hh),
        (hw, text_y - hh),
        (-hw, text_y + hh),
        (hw, text_y + hh),
    ]
    max_corner_r = max(math.hypot(cx, cy) for cx, cy in corners)
    hole_bottom = hole_y - hole_d / 2.0
    text_top = text_y + hh

    # Hard overflow checks
    if text_top > hole_bottom + 0.05:
        return "error", "overlaps the hanging hole"
    if max_corner_r > outer_r + 0.05:
        return "error", "extends past the disc edge"

    # Soft bevel warning
    if bevel_inset > 0.05 and max_corner_r > usable_r + 0.05:
        return "warning", "overlaps the beveled rim"
    return None, ""


def _build_single_valve_tag(
    text_sketch: Any,
    text_y: float,
    diameter: float,
    hole_d: float,
    hole_y: float,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
) -> tuple[bytes, bytes | None]:
    disc_r = diameter / 2.0
    placed_text = (
        text_sketch.moved(Location((0.0, text_y, 0.0)))
        if abs(text_y) > 1e-4
        else text_sketch
    )

    with BuildPart() as base_part:
        with BuildSketch(Plane.XY):
            Circle(disc_r)
        extrude(amount=base_thickness)

        if use_bevel and bevel_radius > 0:
            safe_r = min(bevel_radius, base_thickness * 0.45)
            if safe_r > 0.05:
                try:
                    top_edges = [
                        e
                        for e in base_part.edges()
                        if abs(e.center().Z - base_thickness) < 1e-3
                    ]
                    if top_edges:
                        fillet(top_edges, radius=safe_r)
                except Exception:
                    pass

    with BuildSketch() as hole_sketch:
        Circle(max(0.5, hole_d / 2.0))
    with BuildPart() as hole_part:
        with BuildSketch(Plane.XY.offset(-0.2)):
            insert(hole_sketch.sketch.moved(Location((0.0, hole_y, 0.0))))
        extrude(amount=base_thickness + 0.4)

    final_base = base_part.part - hole_part.part
    final_text = None

    if text_style == STYLE_EMBOSSED:
        with BuildPart() as text_part:
            with BuildSketch(Plane.XY.offset(base_thickness)):
                insert(placed_text)
            extrude(amount=text_depth)
        final_text = text_part.part

    elif text_style == STYLE_DEBOSSED:
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        if deboss_inlay:
            inlay_h = min(deboss_inlay_height, max(0.1, actual_depth - 0.2))
            if inlay_h > 0.05:
                with BuildPart() as inlay_part:
                    with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                        insert(placed_text)
                    extrude(amount=inlay_h)
                final_text = inlay_part.part

    elif text_style == STYLE_LAYERED:
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        split_z = base_thickness - actual_depth

        with BuildPart() as core_cutter:
            with BuildSketch(Plane.XY.offset(split_z)):
                Rectangle(diameter + 10.0, diameter + 10.0)
            extrude(amount=actual_depth + 1.0)
        with BuildPart() as top_cutter:
            with BuildSketch(Plane.XY.offset(-1.0)):
                Rectangle(diameter + 10.0, diameter + 10.0)
            extrude(amount=split_z + 1.0)
        with BuildPart() as text_cut:
            with BuildSketch(Plane.XY.offset(split_z - 0.1)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.3)

        under_part = final_base - core_cutter.part
        top_part = (final_base - top_cutter.part) - text_cut.part
        final_base = top_part
        final_text = under_part

    else:  # STYLE_FLUSH
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        with BuildPart() as inlay_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth)
        final_text = inlay_part.part

    base_stl = _part_to_stl_bytes(final_base)
    text_stl = _part_to_stl_bytes(final_text) if final_text is not None else None
    return base_stl, text_stl


@st.cache_data(ttl=600, show_spinner=False)
def generate_valve_plate_items(
    labels: tuple[str, ...],
    font_name: str,
    font_size: float,
    diameter: float,
    hole_diameter: float,
    hole_margin: float,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
    plate_w: float,
    plate_h: float,
    spacing: float,
    columns_mode: str,
    manual_cols: int,
    text_align: str = "Center",
    line_spacing: float = 1.25,
) -> dict[str, Any]:
    """Generate round valve tags with a top hanging hole and no Braille."""
    diameter = max(12.0, float(diameter))
    hole_d = max(1.0, min(float(hole_diameter), diameter * 0.45))
    hole_m = max(0.8, float(hole_margin))
    disc_r = diameter / 2.0
    hole_y = disc_r - hole_m - hole_d / 2.0
    hole_bottom = hole_y - hole_d / 2.0
    # Center text vertically inside the usable zone below the hanging hole
    text_y = (hole_bottom + (-disc_r)) / 2.0

    bevel_inset = 0.0
    if use_bevel and bevel_radius > 0:
        bevel_inset = min(bevel_radius, base_thickness * 0.45)

    final_sizes = [(diameter, diameter) for _ in labels]
    positions, total_w, total_h, cols = compute_grid_positions(
        final_sizes, plate_w, spacing, columns_mode, manual_cols
    )

    items: list[dict[str, Any]] = []
    fit_issues: list[dict[str, Any]] = []

    for idx, (label, (tx, ty)) in enumerate(zip(labels, positions)):
        safe_label = label if label.strip() else " "
        sketch, tw, th = _measure_text_sketch(
            safe_label,
            font_name,
            font_size,
            text_align=text_align,
            line_spacing=line_spacing,
        )

        sev, reason = _check_valve_text_fit(
            txt_w=tw,
            txt_h=th,
            text_y=text_y,
            diameter=diameter,
            hole_y=hole_y,
            hole_d=hole_d,
            bevel_inset=bevel_inset,
        )
        if sev is not None:
            fit_issues.append(
                {
                    "label": label,
                    "severity": sev,
                    "reason": reason,
                    "content_w": tw,
                    "content_h": th,
                    "diameter": diameter,
                }
            )

        base_stl, text_stl = _build_single_valve_tag(
            text_sketch=sketch,
            text_y=text_y,
            diameter=diameter,
            hole_d=hole_d,
            hole_y=hole_y,
            base_thickness=base_thickness,
            text_depth=text_depth,
            text_style=text_style,
            deboss_inlay=deboss_inlay,
            deboss_inlay_height=deboss_inlay_height,
            use_bevel=use_bevel,
            bevel_radius=bevel_radius,
        )
        items.append(
            {
                "index": idx,
                "label": label,
                "w": diameter,
                "h": diameter,
                "tx": tx,
                "ty": ty,
                "base_stl": base_stl,
                "text_stl": text_stl,
            }
        )

    total_z = base_thickness + (text_depth if text_style == STYLE_EMBOSSED else 0.0)
    fits_plate = (total_w <= plate_w + 1e-3) and (total_h <= plate_h + 1e-3)

    return {
        "items": items,
        "total_w": total_w,
        "total_h": total_h,
        "total_z": total_z,
        "plate_w": plate_w,
        "plate_h": plate_h,
        "cols": cols,
        "fits_plate": fits_plate,
        "fit_issues": fit_issues,
    }


# ---------------------------------------------------------
# Helper: Round Valve Tag Geometry (No Braille, with Hole)
# ---------------------------------------------------------
def _check_valve_text_fit(
    txt_w: float,
    txt_h: float,
    text_y: float,
    diameter: float,
    hole_y: float,
    hole_d: float,
    bevel_inset: float,
) -> tuple[str | None, str]:
    """
    Check whether the 4 corners of the text bounding box fit inside the circular
    valve tag (accounting for bevel inset) and clear the hanging hole.
    Returns (severity, reason) where severity is None, 'warning', or 'error'.
    """
    outer_r = diameter / 2.0
    usable_r = max(0.0, outer_r - bevel_inset)
    hw, hh = txt_w / 2.0, txt_h / 2.0
    corners = [
        (-hw, text_y - hh),
        (hw, text_y - hh),
        (-hw, text_y + hh),
        (hw, text_y + hh),
    ]
    max_corner_r = max(math.hypot(cx, cy) for cx, cy in corners)
    hole_bottom = hole_y - hole_d / 2.0
    text_top = text_y + hh

    # Hard overflow checks
    if text_top > hole_bottom + 0.05:
        return "error", "overlaps the hanging hole"
    if max_corner_r > outer_r + 0.05:
        return "error", "extends past the disc edge"

    # Soft bevel warning
    if bevel_inset > 0.05 and max_corner_r > usable_r + 0.05:
        return "warning", "overlaps the beveled rim"
    return None, ""


def _build_single_valve_tag(
    text_sketch: Any,
    text_y: float,
    diameter: float,
    hole_d: float,
    hole_y: float,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
) -> tuple[bytes, bytes | None]:
    disc_r = diameter / 2.0
    placed_text = (
        text_sketch.moved(Location((0.0, text_y, 0.0)))
        if abs(text_y) > 1e-4
        else text_sketch
    )

    with BuildPart() as base_part:
        with BuildSketch(Plane.XY):
            Circle(disc_r)
        extrude(amount=base_thickness)

        if use_bevel and bevel_radius > 0:
            safe_r = min(bevel_radius, base_thickness * 0.45)
            if safe_r > 0.05:
                try:
                    top_edges = [
                        e
                        for e in base_part.edges()
                        if abs(e.center().Z - base_thickness) < 1e-3
                    ]
                    if top_edges:
                        fillet(top_edges, radius=safe_r)
                except Exception:
                    pass

    with BuildSketch() as hole_sketch:
        Circle(max(0.5, hole_d / 2.0))
    with BuildPart() as hole_part:
        with BuildSketch(Plane.XY.offset(-0.2)):
            insert(hole_sketch.sketch.moved(Location((0.0, hole_y, 0.0))))
        extrude(amount=base_thickness + 0.4)

    final_base = base_part.part - hole_part.part
    final_text = None

    if text_style == STYLE_EMBOSSED:
        with BuildPart() as text_part:
            with BuildSketch(Plane.XY.offset(base_thickness)):
                insert(placed_text)
            extrude(amount=text_depth)
        final_text = text_part.part

    elif text_style == STYLE_DEBOSSED:
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        if deboss_inlay:
            inlay_h = min(deboss_inlay_height, max(0.1, actual_depth - 0.2))
            if inlay_h > 0.05:
                with BuildPart() as inlay_part:
                    with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                        insert(placed_text)
                    extrude(amount=inlay_h)
                final_text = inlay_part.part

    elif text_style == STYLE_LAYERED:
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        split_z = base_thickness - actual_depth

        with BuildPart() as core_cutter:
            with BuildSketch(Plane.XY.offset(split_z)):
                Rectangle(diameter + 10.0, diameter + 10.0)
            extrude(amount=actual_depth + 1.0)
        with BuildPart() as top_cutter:
            with BuildSketch(Plane.XY.offset(-1.0)):
                Rectangle(diameter + 10.0, diameter + 10.0)
            extrude(amount=split_z + 1.0)
        with BuildPart() as text_cut:
            with BuildSketch(Plane.XY.offset(split_z - 0.1)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.3)

        under_part = final_base - core_cutter.part
        top_part = (final_base - top_cutter.part) - text_cut.part
        final_base = top_part
        final_text = under_part

    else:  # STYLE_FLUSH
        actual_depth = min(text_depth, max(0.2, base_thickness - 0.2))
        with BuildPart() as cut_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth + 0.2)
        final_base = final_base - cut_part.part

        with BuildPart() as inlay_part:
            with BuildSketch(Plane.XY.offset(base_thickness - actual_depth)):
                insert(placed_text)
            extrude(amount=actual_depth)
        final_text = inlay_part.part

    base_stl = _part_to_stl_bytes(final_base)
    text_stl = _part_to_stl_bytes(final_text) if final_text is not None else None
    return base_stl, text_stl


@st.cache_data(ttl=600, show_spinner=False)
def generate_valve_plate_items(
    labels: tuple[str, ...],
    font_name: str,
    font_size: float,
    diameter: float,
    hole_diameter: float,
    hole_margin: float,
    base_thickness: float,
    text_depth: float,
    text_style: str,
    deboss_inlay: bool,
    deboss_inlay_height: float,
    use_bevel: bool,
    bevel_radius: float,
    plate_w: float,
    plate_h: float,
    spacing: float,
    columns_mode: str,
    manual_cols: int,
    text_align: str = "Center",
    line_spacing: float = 1.25,
) -> dict[str, Any]:
    """Generate round valve tags with a top hanging hole and no Braille."""
    diameter = max(12.0, float(diameter))
    hole_d = max(1.0, min(float(hole_diameter), diameter * 0.45))
    hole_m = max(0.8, float(hole_margin))
    disc_r = diameter / 2.0
    hole_y = disc_r - hole_m - hole_d / 2.0
    hole_bottom = hole_y - hole_d / 2.0
    # Center text vertically inside the usable zone below the hanging hole
    text_y = (hole_bottom + (-disc_r)) / 2.0

    bevel_inset = 0.0
    if use_bevel and bevel_radius > 0:
        bevel_inset = min(bevel_radius, base_thickness * 0.45)

    final_sizes = [(diameter, diameter) for _ in labels]
    positions, total_w, total_h, cols = compute_grid_positions(
        final_sizes, plate_w, spacing, columns_mode, manual_cols
    )

    items: list[dict[str, Any]] = []
    fit_issues: list[dict[str, Any]] = []

    for idx, (label, (tx, ty)) in enumerate(zip(labels, positions)):
        safe_label = label if label.strip() else " "
        sketch, tw, th = _measure_text_sketch(
            safe_label,
            font_name,
            font_size,
            text_align=text_align,
            line_spacing=line_spacing,
        )

        sev, reason = _check_valve_text_fit(
            txt_w=tw,
            txt_h=th,
            text_y=text_y,
            diameter=diameter,
            hole_y=hole_y,
            hole_d=hole_d,
            bevel_inset=bevel_inset,
        )
        if sev is not None:
            fit_issues.append(
                {
                    "label": label,
                    "severity": sev,
                    "reason": reason,
                    "content_w": tw,
                    "content_h": th,
                    "diameter": diameter,
                }
            )

        base_stl, text_stl = _build_single_valve_tag(
            text_sketch=sketch,
            text_y=text_y,
            diameter=diameter,
            hole_d=hole_d,
            hole_y=hole_y,
            base_thickness=base_thickness,
            text_depth=text_depth,
            text_style=text_style,
            deboss_inlay=deboss_inlay,
            deboss_inlay_height=deboss_inlay_height,
            use_bevel=use_bevel,
            bevel_radius=bevel_radius,
        )
        items.append(
            {
                "index": idx,
                "label": label,
                "w": diameter,
                "h": diameter,
                "tx": tx,
                "ty": ty,
                "base_stl": base_stl,
                "text_stl": text_stl,
            }
        )

    total_z = base_thickness + (text_depth if text_style == STYLE_EMBOSSED else 0.0)
    fits_plate = (total_w <= plate_w + 1e-3) and (total_h <= plate_h + 1e-3)

    return {
        "items": items,
        "total_w": total_w,
        "total_h": total_h,
        "total_z": total_z,
        "plate_w": plate_w,
        "plate_h": plate_h,
        "cols": cols,
        "fits_plate": fits_plate,
        "fit_issues": fit_issues,
    }


# ---------------------------------------------------------
# Helper: Persistent Default Templates (JSON in millimeters)
# ---------------------------------------------------------
_APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
TEMPLATES_PATH = _APP_DIR / "lamacoid_templates.json"

SIGNAGE_DIM_KEYS: dict[str, str] = {
    "mount_diameter_mm": "sg_mount_diameter",
    "mount_edge_x_mm": "sg_mount_edge_x",
    "mount_edge_y_mm": "sg_mount_edge_y",
    "mount_pitch_x_mm": "sg_mount_pitch_x",
    "mount_pitch_y_mm": "sg_mount_pitch_y",
    "font_size_mm": "font_size",
    "braille_dot_diameter_mm": "br_dia",
    "braille_dot_height_mm": "br_h",
    "braille_gap_mm": "br_gap",
    "fixed_width_mm": "fixed_w",
    "fixed_height_mm": "fixed_h",
    "margin_x_mm": "margin_x",
    "margin_y_mm": "margin_y",
    "base_thickness_mm": "base_t",
    "text_depth_mm": "text_d",
    "deboss_inlay_height_mm": "inlay_h",
    "bevel_radius_mm": "bevel_r",
    "plate_w_mm": "plate_w",
    "plate_h_mm": "plate_h",
    "spacing_mm": "spacing",
}

VALVE_DIM_KEYS: dict[str, str] = {
    "font_size_mm": "vt_font_size",
    "diameter_mm": "vt_dia",
    "hole_diameter_mm": "vt_hole_d",
    "hole_margin_mm": "vt_hole_m",
    "base_thickness_mm": "vt_base_t",
    "text_depth_mm": "vt_text_d",
    "deboss_inlay_height_mm": "vt_inlay_h",
    "bevel_radius_mm": "vt_bevel_r",
    "plate_w_mm": "vt_plate_w",
    "plate_h_mm": "vt_plate_h",
    "spacing_mm": "vt_spacing",
}


def load_templates_store() -> dict[str, Any]:
    if not TEMPLATES_PATH.exists():
        return {"signage": {}, "valve": {}, "defaults": {}}
    try:
        data = json.loads(TEMPLATES_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"signage": {}, "valve": {}, "defaults": {}}
        data.setdefault("signage", {})
        data.setdefault("valve", {})
        data.setdefault("defaults", {})
        return data
    except (OSError, json.JSONDecodeError):
        return {"signage": {}, "valve": {}, "defaults": {}}


def save_templates_store(store: dict[str, Any]) -> None:
    TEMPLATES_PATH.write_text(json.dumps(store, indent=2), encoding="utf-8")


def convert_display_units() -> None:
    """Keep sign dimensions and hole locations together when changing units."""
    to_inches = st.session_state["global_units"] == UNIT_SYSTEMS["in"]
    old, new = ("mm", "in") if to_inches else ("in", "mm")
    scale = 1.0 / MM_PER_INCH if to_inches else MM_PER_INCH
    for widget in (*SIGNAGE_DIM_KEYS.values(), *VALVE_DIM_KEYS.values()):
        previous = st.session_state.get(f"{widget}_{old}")
        if previous is not None:
            st.session_state[f"{widget}_{new}"] = previous * scale


def apply_template_to_session(kind: str, tpl: dict[str, Any]) -> None:
    """Restore the display units and convert saved millimeter dimensions for the widgets."""
    saved_units = tpl.get("units")
    if isinstance(saved_units, str) and saved_units in UNIT_SYSTEMS:
        st.session_state["global_units"] = UNIT_SYSTEMS[saved_units]

    is_imperial = st.session_state.get("global_units") == UNIT_SYSTEMS["in"]
    u_label = "in" if is_imperial else "mm"
    u_scale = MM_PER_INCH if is_imperial else 1.0
    dim_map = SIGNAGE_DIM_KEYS if kind == "signage" else VALVE_DIM_KEYS
    for tpl_key, widget_base in dim_map.items():
        if tpl_key in tpl and tpl[tpl_key] is not None:
            val_mm = float(tpl[tpl_key])
            val_u = val_mm / u_scale
            if not tpl_key.startswith("mount_"):
                val_u = round(val_u, 3 if u_label == "in" else 1)
            st.session_state[f"{widget_base}_{u_label}"] = val_u

    non_dim = tpl.get("values", {})
    if kind == "signage" and "sg_mount_count" not in non_dim:
        st.session_state["sg_mount_count"] = "None"
    for w_key, w_val in non_dim.items():
        st.session_state[w_key] = w_val


def seed_default_template_once(kind: str) -> None:
    """On a fresh session, load the saved default template (if one exists) before widgets render."""
    flag = f"_tpl_seeded_{kind}"
    if st.session_state.get(flag):
        return
    st.session_state[flag] = True
    store = load_templates_store()
    default_name = store.get("defaults", {}).get(kind)
    if default_name and default_name in store.get(kind, {}):
        apply_template_to_session(kind, store[kind][default_name])


def _cb_load_template(kind: str, sel_key: str) -> None:
    name = st.session_state.get(sel_key)
    if not name:
        return
    store = load_templates_store()
    tpl = store.get(kind, {}).get(name)
    if tpl:
        apply_template_to_session(kind, tpl)
        st.toast(f"Loaded template '{name}'.")


def _cb_set_default_template(kind: str, sel_key: str) -> None:
    name = st.session_state.get(sel_key)
    if not name:
        return
    store = load_templates_store()
    if name in store.get(kind, {}):
        store.setdefault("defaults", {})[kind] = name
        save_templates_store(store)
        st.toast(f"Set '{name}' as the default {kind} template.")


def _cb_delete_template(kind: str, sel_key: str) -> None:
    name = st.session_state.get(sel_key)
    if not name:
        return
    store = load_templates_store()
    if name in store.get(kind, {}):
        del store[kind][name]
        if store.get("defaults", {}).get(kind) == name:
            store["defaults"].pop(kind, None)
        save_templates_store(store)
        st.toast(f"Deleted template '{name}'.")


def render_template_expander(
    kind: str,
    current_snapshot: dict[str, Any],
) -> None:
    store = load_templates_store()
    templates = store.get(kind, {})
    default_name = store.get("defaults", {}).get(kind)
    names = sorted(templates.keys())
    sel_key = f"tpl_sel_{kind}"
    saved_key = f"_tpl_saved_{kind}"
    saved = st.session_state.pop(saved_key, None)
    if saved is not None:
        st.session_state[sel_key] = saved[0]

    with st.expander("Templates", icon=":material/bookmark:"):
        if names:
            if sel_key not in st.session_state or st.session_state[sel_key] not in names:
                st.session_state[sel_key] = default_name if default_name in names else names[0]

            st.selectbox(
                "Saved templates",
                names,
                key=sel_key,
                format_func=lambda n: f"{n} (default)" if n == default_name else n,
                help="Choose a previously saved template to load, set as startup default, or delete.",
            )
            bc1, bc2, bc3 = st.columns(3)
            with bc1:
                st.button(
                    "Load",
                    key=f"tpl_load_{kind}",
                    width="stretch",
                    on_click=_cb_load_template,
                    args=(kind, sel_key),
                )
            with bc2:
                st.button(
                    "Set default",
                    key=f"tpl_def_{kind}",
                    width="stretch",
                    on_click=_cb_set_default_template,
                    args=(kind, sel_key),
                )
            with bc3:
                st.button(
                    "Delete",
                    key=f"tpl_del_{kind}",
                    width="stretch",
                    on_click=_cb_delete_template,
                    args=(kind, sel_key),
                )
        else:
            st.caption("No saved templates yet.")

        st.divider()
        sc1, sc2 = st.columns([2, 1], vertical_alignment="bottom")
        with sc1:
            new_name = st.text_input(
                "Save current settings as",
                placeholder="e.g. Standard room sign",
                key=f"tpl_new_name_{kind}",
                help="Saves the current units, dimensions, font, style, layout, and colors.",
            )
        with sc2:
            make_default = st.checkbox(
                "Set as default",
                value=not bool(default_name),
                key=f"tpl_make_def_{kind}",
                help="Automatically load this template whenever you open the app.",
            )

        if st.button("Save template", key=f"tpl_save_{kind}", type="secondary", icon=":material/save:", width="stretch"):
            clean = new_name.strip()
            if not clean:
                st.warning("Enter a template name before saving.")
            else:
                store = load_templates_store()
                store.setdefault(kind, {})[clean] = current_snapshot
                if make_default:
                    store.setdefault("defaults", {})[kind] = clean
                try:
                    save_templates_store(store)
                except OSError as exc:
                    st.error(f"Could not save the template: {exc}")
                else:
                    st.session_state[saved_key] = (clean, make_default)
                    st.rerun()

        if saved is not None:
            name, made_default = saved
            st.success(f"Saved template '{name}' and set it as default." if made_default else f"Saved template '{name}'.")


@st.cache_data(ttl=3600, show_spinner=False)
def latest_release() -> tuple[Release | None, bool]:
    try:
        return check_for_update(), True
    except (OSError, ValueError, http.client.HTTPException):
        return None, False


@st.fragment(run_every="1h")
def render_updates() -> None:
    packaged = sys.platform == "win32" and getattr(sys, "frozen", False)
    release, checked = latest_release()
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Version {VERSION}", width="content")
        check_clicked = st.button(
            "Check for updates", on_click=latest_release.clear, icon=":material/refresh:", size="small",
        )
        with st.popover("Changelog", icon=":material/history:", size="small"):
            if release:
                st.markdown(f"**Available update · {release.tag}**")
                st.text(release.notes)
            st.markdown(Path(__file__).with_name("CHANGELOG.md").read_text(encoding="utf-8"))
            st.link_button("All releases on GitHub", RELEASES)
        if release:
            st.badge(f"{release.tag} available", icon=":material/upgrade:")
        elif not checked:
            st.caption("Couldn’t check GitHub. Try again when you’re online.", width="content")
        elif check_clicked:
            st.caption("You're up to date.", width="content")
        if release and not packaged:
            st.link_button(f"Download {release.tag}", f"{RELEASES}/tag/{release.tag}")
        update = release and packaged and st.button(
            f"Update to {release.tag}", type="primary", icon=":material/download:",
            help="Downloads and verifies the EXE, then restarts the app. Save your settings first.",
        )
    if release and update:
        bar = st.progress(0, text=f"Connecting to GitHub for {release.tag}…")
        total = release.size
        tag = release.tag

        def show_download(received: int) -> None:
            percent = received * 100 // total
            if received == total:
                bar.progress(100, text=f"Download complete. Verifying {tag}…")
            else:
                bar.progress(percent, text=(
                    f"Downloading {tag} · {percent}% · "
                    f"{received / 1_000_000:.1f} of {total / 1_000_000:.1f} MB"
                ))

        def show_verified() -> None:
            bar.progress(100, text=f"{tag} verified. Restarting Lamacoid…")

        try:
            install_update(release, on_progress=show_download, on_verified=show_verified)
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            bar.empty()
            st.error(f"Update failed. {exc}")
            st.link_button("Get the release on GitHub", f"{RELEASES}/tag/{release.tag}")


# ---------------------------------------------------------
# Streamlit Web GUI
# ---------------------------------------------------------
st.set_page_config(page_title="Lamacoid 3MF Generator", page_icon=":material/signpost:", layout="wide")
st.title("Lamacoid 3MF generator")
render_updates()
st.caption(
    "Design multicolor signs and valve tags for Bambu Studio, OrcaSlicer, and PrusaSlicer."
)

units_slot = st.container()
tab_signage, tab_valve = st.tabs(
    [":material/signpost: Signage", ":material/adjust: Valve tags"],
    on_change="rerun",
    key="active_tab",
)
if tab_signage.open:
    seed_default_template_once("signage")
elif tab_valve.open:
    seed_default_template_once("valve")

st.session_state.setdefault("global_units", UNIT_SYSTEMS["mm"])
unit_system = units_slot.segmented_control(
    "Units",
    list(UNIT_SYSTEMS.values()),
    key="global_units",
    on_change=convert_display_units,
    required=True,
    help="Switch displayed inputs and measurements between millimeters (mm) and inches (in). Exported .3mf files are always accurately scaled in mm for slicers.",
)
is_imperial = unit_system == UNIT_SYSTEMS["in"]
u_label = "in" if is_imperial else "mm"
u_scale = MM_PER_INCH if is_imperial else 1.0


def to_mm(val: float) -> float:
    return float(val) * u_scale


def fmt_dim(val_mm: float) -> str:
    return f"{val_mm / u_scale:.2f}" if is_imperial else f"{val_mm:.1f}"


def dim_cfg(
    min_mm: float,
    max_mm: float,
    default_mm: float,
    step_mm: float,
) -> dict[str, float | str]:
    if is_imperial:
        return {
            "min_value": round(min_mm / MM_PER_INCH, 3),
            "max_value": round(max_mm / MM_PER_INCH, 2),
            "value": round(default_mm / MM_PER_INCH, 2),
            "step": max(0.005, round(step_mm / MM_PER_INCH, 3)),
            "format": "%.3f",
        }
    return {
        "min_value": float(min_mm),
        "max_value": float(max_mm),
        "value": float(default_mm),
        "step": float(step_mm),
        "format": "%.1f",
    }


def render_live_multiline_input(
    state_prefix: str,
    label: str,
    default_text: str,
) -> str:
    """
    Multi-line text editor using native st.text_input(..., live='1s') per line
    so the 3D preview updates automatically every second as you type with no Ctrl+Enter.
    """
    count_key = f"{state_prefix}_line_count"
    if count_key not in st.session_state:
        seed_lines = default_text.split("\n") if default_text else [""]
        st.session_state[count_key] = max(1, len(seed_lines))
        for i, ln in enumerate(seed_lines):
            st.session_state[f"{state_prefix}_line_{i}"] = ln

    count = int(st.session_state[count_key])
    st.caption(f"{label} (updates automatically ~1s after typing)")
    lines: list[str] = []
    for i in range(count):
        lk = f"{state_prefix}_line_{i}"
        if lk not in st.session_state:
            st.session_state[lk] = ""
        val = st.text_input(
            f"{label} line {i + 1}",
            key=lk,
            label_visibility="collapsed",
            placeholder=f"Line {i + 1}",
            live="1s",
        )
        lines.append(val or "")

    bc1, bc2, _ = st.columns([1, 1, 2])
    with bc1:
        if st.button(
            "Add line",
            key=f"{state_prefix}_add_line",
            icon=":material/add:",
            width="stretch",
            disabled=(count >= 8),
        ):
            st.session_state[count_key] = count + 1
            st.session_state[f"{state_prefix}_line_{count}"] = ""
            st.rerun()
    with bc2:
        if st.button(
            "Remove line",
            key=f"{state_prefix}_rem_line",
            icon=":material/remove:",
            width="stretch",
            disabled=(count <= 1),
        ):
            st.session_state[count_key] = count - 1
            st.session_state.pop(f"{state_prefix}_line_{count - 1}", None)
            st.rerun()

    return "\n".join(lines)


_LIVE_TEXTAREA_HTML = """
<div class="lta-wrap">
  <div class="lta-label-row">
    <label class="lta-label" for="lta-input"></label>
    <span class="lta-help" title="Type one or more lines (press Enter for a new line). Updates automatically ~1 second after you pause typing or when clicking outside.">?</span>
  </div>
  <textarea id="lta-input" class="lta-box" rows="3"></textarea>
</div>
"""

_LIVE_TEXTAREA_CSS = """
.lta-wrap {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  font-family: var(--st-font, sans-serif);
}
.lta-label-row {
  display: flex;
  align-items: center;
  gap: 0.35rem;
}
.lta-label {
  font-size: 0.875rem;
  font-weight: 400;
  color: var(--st-text-color, inherit);
}
.lta-help {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 15px;
  height: 15px;
  border-radius: 50%;
  border: 1px solid rgba(128, 128, 128, 0.6);
  color: rgba(128, 128, 128, 0.9);
  font-size: 10px;
  font-weight: 600;
  cursor: help;
  user-select: none;
}
.lta-box {
  width: 100%;
  box-sizing: border-box;
  min-height: 88px;
  padding: 0.55rem 0.7rem;
  border-radius: 0.5rem;
  border: 1px solid rgba(128, 128, 128, 0.35);
  background: var(--st-secondary-background-color, rgba(128, 128, 128, 0.08));
  color: var(--st-text-color, inherit);
  font-family: inherit;
  font-size: 0.9rem;
  line-height: 1.4;
  resize: vertical;
  outline: none;
  transition: border-color 0.15s ease;
}
.lta-box:focus {
  border-color: var(--st-primary-color, #ff4b4b);
  box-shadow: 0 0 0 1px var(--st-primary-color, #ff4b4b);
}
"""

_LIVE_TEXTAREA_JS = """
export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const root = parentElement;
  const labelEl = root.querySelector('.lta-label');
  const box = root.querySelector('.lta-box');

  if (!box) return;

  labelEl.textContent = (data && data.label) ? data.label : 'Text content';
  box.placeholder = (data && data.placeholder) ? data.placeholder : '';

  const delayMs = (data && data.delayMs) ? data.delayMs : 1000;
  const incoming = (data && typeof data.value === 'string') ? data.value : '';

  // Only overwrite the textarea value when it isn't actively being edited,
  // so cursor position and in-progress typing are never interrupted by reruns.
  // Check root.activeElement too because isolate_styles=True mounts inside a ShadowRoot.
  const isFocused = (root.activeElement === box) || (document.activeElement === box);
  if (!isFocused && box.value !== incoming && box.dataset.dirty !== '1') {
    box.value = incoming;
  }

  // Bind listeners once per mounted element
  if (box.dataset.bound !== '1') {
    box.dataset.bound = '1';
    let timer = null;
    let lastSent = incoming;

    const commit = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      box.dataset.dirty = '0';
      if (box.value !== lastSent) {
        lastSent = box.value;
        setStateValue('text', box.value);
      }
    };

    box.addEventListener('input', () => {
      box.dataset.dirty = '1';
      if (timer) clearTimeout(timer);
      timer = setTimeout(commit, delayMs);
    });

    box.addEventListener('blur', commit);

    return () => {
      if (timer) clearTimeout(timer);
    };
  }
}
"""

_live_textarea_component = st.components.v2.component(
    "lamacoid_live_textarea",
    html=_LIVE_TEXTAREA_HTML,
    css=_LIVE_TEXTAREA_CSS,
    js=_LIVE_TEXTAREA_JS,
)


def live_textarea(
    label: str,
    default_value: str,
    key: str,
    placeholder: str = "Type here... (Enter for new line)",
    delay_ms: int = 1000,
) -> str:
    """Multi-line textarea that auto-applies after a short pause (no Ctrl+Enter)."""
    state_key = f"{key}_val"
    if state_key not in st.session_state:
        st.session_state[state_key] = default_value

    result = _live_textarea_component(
        key=key,
        data={
            "label": label,
            "value": st.session_state[state_key],
            "placeholder": placeholder,
            "delayMs": delay_ms,
        },
        on_text_change=lambda: None,
    )
    if result is not None and getattr(result, "text", None) is not None:
        st.session_state[state_key] = str(result.text)
    return str(st.session_state[state_key])


def _init_defaults(defaults: dict[str, Any]) -> None:
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def render_batch_labels(key: str, *, pasted: bool, valve: bool = False) -> list[str]:
    if pasted:
        raw_labels = st.text_area(
            "Labels, one per line",
            key=f"{key}_batch_labels",
            placeholder="V-01\nCHW SUPPLY\nV-12" if valve else "ELECTRICAL\nMECH 204\nSTORAGE",
            help="Paste a list in print order. Blank lines are ignored and duplicate labels print as separate tags.",
            persist_state="session",
        ) or ""
        labels = [label for line in raw_labels.splitlines() if (label := line.strip())]
        count = len(labels)
    else:
        prefix_col, suffix_col = st.columns(2)
        prefix = prefix_col.text_input(
            "Prefix", value="V-" if valve else "RM ", key=f"{key}_prefix", live="1s", persist_state="session",
        )
        suffix = suffix_col.text_input("Suffix", key=f"{key}_suffix", live="1s", persist_state="session")
        start_col, end_col, step_col, pad_col = st.columns(4)
        start = int(start_col.number_input(
            "Start", value=1 if valve else 101, step=1, key=f"{key}_start", persist_state="session",
        ))
        end = int(end_col.number_input(
            "End", value=6 if valve else 106, step=1, key=f"{key}_end",
            help="Use an end number below Start to count down.", persist_state="session",
        ))
        step = int(step_col.number_input(
            "Step", min_value=1, value=1, step=1, key=f"{key}_step",
            help="Difference between consecutive numbers.", persist_state="session",
        ))
        pad = int(pad_col.number_input(
            "Pad digits", min_value=0, max_value=8, value=2 if valve else 0, step=1, key=f"{key}_pad",
            help="Minimum number of digits, including leading zeros.", persist_state="session",
        ))
        count = abs(end - start) // step + 1
        labels = build_room_labels(prefix, suffix, start, end, step, pad) if count <= MAX_BATCH_LABELS else []

    if count > MAX_BATCH_LABELS:
        st.error(
            f"This batch contains {count:,} tags. Split it into batches of {MAX_BATCH_LABELS} or fewer to preview and export.",
            title="Batch too large",
        )
        return []

    if labels:
        with st.expander(f"Review {count} {'label' if count == 1 else 'labels'}", icon=":material/list:"):
            st.text("\n".join(labels))
    return labels


def mount_dimension(label: str, field: str, default_mm: float) -> float:
    key = f"sg_mount_{field}_{u_label}"
    digits = 3 if is_imperial else 2
    st.session_state.setdefault(key, round(default_mm / u_scale, digits))
    value = st.number_input(
        f"{label} ({u_label})",
        key=key,
        min_value=0.001 if is_imperial else 0.01,
        step=0.005 if is_imperial else 0.1,
        format=f"%.{digits}f",
        persist_state="session",
    )
    return to_mm(value)


def convert_mount_reference() -> None:
    """Switch between offsets and spacing using the first sign's actual dimensions."""
    size = st.session_state.get("sg_reference_size")
    if not size:
        return
    from_edge = st.session_state["sg_mount_reference"] == "Edge to center"
    source, target = ("pitch", "edge") if from_edge else ("edge", "pitch")
    for axis, span in zip(("x", "y"), size):
        previous = st.session_state.get(f"sg_mount_{source}_{axis}_{u_label}")
        if previous is None:
            continue
        length = span / u_scale
        value = (length - previous) / 2 if from_edge else length - 2 * previous
        if value >= (0.001 if is_imperial else 0.01):
            st.session_state[f"sg_mount_{target}_{axis}_{u_label}"] = value


def render_mounting_holes() -> MountingHoles | None:
    pattern = st.segmented_control(
        "Mounting holes", ["None", "2 holes", "4 holes"],
        key="sg_mount_count", required=True, persist_state="session",
        help="Two holes sit halfway up the left and right edges. Four form a centered rectangle.",
    )
    if pattern == "None":
        return None

    count = 4 if pattern == "4 holes" else 2
    reference = st.segmented_control(
        "Measure from", ["Edge to center", "Center to center"],
        key="sg_mount_reference", required=True, persist_state="session",
        on_change=convert_mount_reference,
        help="For a batch with mixed sizes, switching measurements uses the first sign as the reference.",
    )
    from_edge = reference == "Edge to center"
    width, height = st.session_state.get("sg_reference_size", (80.0, 30.0))
    vertical = 0.0
    with st.grid("auto", min_column_width=165):
        diameter = mount_dimension("Hole diameter", "diameter", 3.2)
        if from_edge:
            horizontal = mount_dimension("Left and right edges", "edge_x", 5.0)
            if count == 4:
                vertical = mount_dimension("Top and bottom edges", "edge_y", 5.0)
        else:
            horizontal = mount_dimension("Horizontal spacing", "pitch_x", max(width - 10, width / 2))
            if count == 4:
                vertical = mount_dimension("Vertical spacing", "pitch_y", max(height - 10, height / 2))
    return MountingHoles(count, diameter, from_edge, horizontal, vertical)


def render_plate_fit(plate_data: dict[str, Any]) -> None:
    plate_size = f"{fmt_dim(plate_data['plate_w'])} × {fmt_dim(plate_data['plate_h'])} {u_label}"
    if plate_data["fits_plate"]:
        st.caption(f":material/check_circle: Fits the {plate_size} build plate.")
    else:
        st.warning(
            f"The arrangement is larger than the {plate_size} build plate. "
            "Adjust the layout here or arrange the parts in your slicer before printing.",
            title="Layout exceeds build plate",
            icon=":material/warning:",
        )


def find_bambu_studio() -> Path | None:
    for base, subdir in (
        (os.environ.get("ProgramFiles"), "Bambu Studio"),
        (os.environ.get("ProgramFiles(x86)"), "Bambu Studio"),
        (os.environ.get("LOCALAPPDATA"), "Programs/Bambu Studio"),
    ):
        if base:
            executable = Path(base) / subdir / "bambu-studio.exe"
            if executable.is_file():
                return executable
    return None


@st.cache_resource(show_spinner=False)
def _bambu_exports_folder() -> tempfile.TemporaryDirectory:
    """Keep exports available while Bambu Studio opens them, across Streamlit reruns."""
    return tempfile.TemporaryDirectory(prefix="lamacoid-")


def render_3mf_actions(
    items: list[dict[str, Any]], base_color: str, text_color: str, *, valve: bool = False,
) -> None:
    count = len(items)
    first = sanitize_filename(items[0]["label"])[:72].lower()
    last = sanitize_filename(items[-1]["label"])[:72].lower()
    filename_prefix = "valve_tag" if valve else "lamacoid"
    filename = f"{filename_prefix}_{first}.3mf" if count == 1 else f"{filename_prefix}s_{first}_to_{last}.3mf"
    noun = "valve tag" if valve else "tag"
    file_data = partial(create_bambu_3mf, items, base_color, text_color)
    key = "vt" if valve else "sg"

    local_windows = sys.platform == "win32" and st.get_option("server.address") in {"127.0.0.1", "localhost", "::1"}
    studio = find_bambu_studio() if local_windows else None
    actions = st.container(horizontal=local_windows)
    open_model = False
    if local_windows:
        open_model = actions.button(
            "Open in Bambu Studio",
            type="primary",
            icon=":material/open_in_new:",
            key=f"{key}_open_bambu",
            disabled=studio is None,
            help="Opens the current 3MF in the desktop app." if studio else "Install Bambu Studio to use this shortcut.",
        )
    actions.download_button(
        label=f"Download 3MF ({count} {noun}{'s' if count != 1 else ''})",
        data=file_data,
        file_name=filename,
        mime="application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
        on_click="ignore",
        type="secondary" if studio else "primary",
        icon=":material/download:",
        width="content" if local_windows else "stretch",
        key=f"{key}_download",
    )
    if open_model and studio is not None:
        with st.spinner("Opening model in Bambu Studio…"):
            try:
                folder = Path(tempfile.mkdtemp(dir=_bambu_exports_folder().name))
                model = folder / filename
                model.write_bytes(file_data())
                subprocess.Popen([str(studio), str(model)], cwd=studio.parent)
            except (OSError, ValueError) as exc:
                st.error(f"Could not open the model in Bambu Studio: {exc}")
            else:
                st.toast("Opening model in Bambu Studio…")


if tab_signage.open:
    with tab_signage:
        _init_defaults(
            {
                "sg_mode": "Single",
                "sg_text": "HELLO 3MF",
                "sg_text_align": "Center",
                "sg_line_spacing": 1.25,
                "sg_font": FONT_OPTIONS[0],
                "sg_add_braille": False,
                "sg_br_pos": "Below text",
                "sg_sizing_mode": "Auto (text + margins)",
                "sg_mount_count": "None",
                "sg_mount_reference": "Edge to center",
                "sg_uniform_size": True,
                "sg_style": STYLE_EMBOSSED,
                "sg_deboss_inlay": True,
                "sg_roundness": 0.3,
                "sg_use_bevel": True,
                "sg_plate_preset": "Bambu 256 × 256 mm",
                "sg_cols_mode": "Auto",
                "sg_manual_cols": 3,
                "sg_base_color": "#1F2937",
                "sg_text_color": "#F59E0B",
            }
        )
        col_ctrl, col_preview = st.columns([1.05, 1.35], gap="large")
        with col_ctrl:
            sg_tpl_slot = st.container()
            st.subheader("1. Sign labels")
            mode = st.segmented_control(
                "Generation mode",
                ["Single", "Batch (room numbers)", MODE_LABEL_LIST],
                key="sg_mode",
                required=True,
                wrap=True,
                persist_state="session",
            )
            signage_batch = mode != "Single"

            uniform_size = False
            plate_preset = "Bambu 256 × 256 mm"
            plate_w, plate_h = PLATE_PRESETS[plate_preset]
            spacing = 6.0
            columns_mode = "Auto"
            manual_cols = 4

            if signage_batch:
                labels = render_batch_labels("sg", pasted=mode == MODE_LABEL_LIST)
            else:
                text_input = live_textarea(
                    label="Text content",
                    default_value=st.session_state.get("sg_text", "HELLO 3MF"),
                    key="sg_live_ta",
                    placeholder="Type text... press Enter for a new line (auto-updates)",
                    delay_ms=1000,
                )
                st.session_state["sg_text"] = text_input
                labels = [text_input if text_input.strip() else "TEXT"]

            al1, al2 = st.columns([1.4, 1], vertical_alignment="bottom")
            with al1:
                text_align = st.segmented_control(
                    "Justification",
                    ["Left", "Center", "Right"],
                    key="sg_text_align",
                    help="Horizontal alignment for multi-line text blocks.",
                )
            with al2:
                line_spacing = float(
                    st.number_input(
                        "Line spacing",
                        min_value=0.9,
                        max_value=3.0,
                        step=0.05,
                        format="%.2f",
                        key="sg_line_spacing",
                        help="Vertical spacing multiplier between lines of multi-line text (1.25 is standard).",
                    )
                )

            f1, f2 = st.columns(2)
            with f1:
                font_choice = st.selectbox("Font family", FONT_OPTIONS, key="sg_font", help="Typeface used to generate the 3D lettering.")
            with f2:
                font_size = to_mm(
                    st.number_input(
                        f"Font size ({u_label})",
                        key=f"font_size_{u_label}",
                        help="Height of the lettering in the selected unit.",
                        **dim_cfg(2.0, 100.0, 12.0, 0.5),
                    )
                )

            add_braille = st.checkbox(
                "Add Grade 1 Braille alongside text",
                value=False,
                key="sg_add_braille",
                help="Adds raised domed Braille dots in the text color (AMS slot 2), automatically adding the number indicator before digits.",
            )
            braille_position = "Below text"
            braille_dot_diameter = 1.5
            braille_dot_height = 0.7
            braille_gap = 4.5
            if add_braille:
                br1, br2, br3, br4 = st.columns(4)
                with br1:
                    braille_position = st.selectbox("Position", ["Below text", "Above text"], key="sg_br_pos", help="Place the tactile Braille row below or above the printed text.")
                with br2:
                    braille_dot_diameter = to_mm(
                        st.number_input(
                            f"Dot dia. ({u_label})",
                            key=f"br_dia_{u_label}",
                            help="Diameter of each domed Braille dot (ADA standard is ~1.5 mm).",
                            **dim_cfg(1.0, 3.0, 1.5, 0.1),
                        )
                    )
                with br3:
                    braille_dot_height = to_mm(
                        st.number_input(
                            f"Dot height ({u_label})",
                            key=f"br_h_{u_label}",
                            help="Height of each raised Braille dome above the base (ADA standard is 0.6–0.9 mm).",
                            **dim_cfg(0.3, 2.0, 0.7, 0.1),
                        )
                    )
                with br4:
                    braille_gap = to_mm(
                        st.number_input(
                            f"Gap ({u_label})",
                            key=f"br_gap_{u_label}",
                            help="Clear vertical space between the printed text and the Braille line.",
                            **dim_cfg(1.5, 20.0, 4.5, 0.5),
                        )
                    )
                sample_cells = text_to_braille_cells(labels[0]) if labels else []
                if sample_cells:
                    st.caption(f"Braille preview ({labels[0]}): `{braille_cells_to_unicode(sample_cells)}`")

            st.subheader("2. Dimensions and margins")
            sizing_mode = st.segmented_control(
                "Sizing mode",
                ["Auto (text + margins)", "Fixed width", "Fixed height", "Fixed both"],
                key="sg_sizing_mode",
                help="Choose whether the base automatically fits the text plus margins or uses fixed outer dimensions.",
            )

            m1, m2 = st.columns(2)
            fixed_w, fixed_h = 80.0, 30.0
            margin_x, margin_y = 8.0, 6.0

            with m1:
                if sizing_mode in ("Fixed width", "Fixed both"):
                    fixed_w = to_mm(
                        st.number_input(
                            f"Fixed width ({u_label})",
                            key=f"fixed_w_{u_label}",
                            help="Exact outer width of the sign base.",
                            **dim_cfg(10.0, 300.0, 80.0, 1.0),
                        )
                    )
                else:
                    margin_x = to_mm(
                        st.number_input(
                            f"Horizontal margin ({u_label})",
                            key=f"margin_x_{u_label}",
                            help="Padding added to both the left and right sides of the text.",
                            **dim_cfg(1.0, 50.0, 8.0, 0.5),
                        )
                    )

            with m2:
                if sizing_mode in ("Fixed height", "Fixed both"):
                    fixed_h = to_mm(
                        st.number_input(
                            f"Fixed height ({u_label})",
                            key=f"fixed_h_{u_label}",
                            help="Exact outer height of the sign base.",
                            **dim_cfg(10.0, 300.0, 30.0, 1.0),
                        )
                    )
                else:
                    margin_y = to_mm(
                        st.number_input(
                            f"Vertical margin ({u_label})",
                            key=f"margin_y_{u_label}",
                            help="Padding added above and below the text (and Braille if enabled).",
                            **dim_cfg(1.0, 50.0, 6.0, 0.5),
                        )
                    )

            if signage_batch:
                uniform_size = st.checkbox(
                    "Match all tags to the widest label",
                    key="sg_uniform_size",
                    help="Keeps every sign in the batch the same outer size.",
                )

            mounting = render_mounting_holes()

            st.subheader("3. Thickness, text style, and shape")
            text_style = st.segmented_control(
                "Text style",
                [STYLE_EMBOSSED, STYLE_DEBOSSED, STYLE_FLUSH, STYLE_LAYERED],
                key="sg_style",
                help="Embossed raises text on top. Debossed cuts an engraved pocket (with optional colored floor inlay). Flush inlay fills the pocket level with the top surface. Layered lamacoid puts a solid text-colored sheet underneath the cut-out top layer (zero gaps on tiny text & only 1 filament swap).",
            )

            t1, t2 = st.columns(2)
            with t1:
                base_thickness = to_mm(
                    st.number_input(
                        f"Base thickness ({u_label})",
                        key=f"base_t_{u_label}",
                        help="Total thickness (Z height) of the sign backing plate.",
                        **dim_cfg(1.0, 50.0, 4.0, 0.2),
                    )
                )
            with t2:
                text_depth = to_mm(
                    st.number_input(
                        f"Text depth / height ({u_label})",
                        key=f"text_d_{u_label}",
                        help="How far embossed text sticks up, or how deep debossed/flush text cuts into the base.",
                        **dim_cfg(0.2, 20.0, 1.0, 0.2),
                    )
                )

            deboss_inlay = True
            deboss_inlay_height = 0.4
            if text_style == STYLE_DEBOSSED:
                d1, d2 = st.columns(2, vertical_alignment="bottom")
                with d1:
                    deboss_inlay = st.checkbox(
                        "Color engraved text (recessed inlay)",
                        key="sg_deboss_inlay",
                        help="Keeps the text engraved into the base with a colored layer at the bottom of the recess. Uncheck for a single-color empty cavity.",
                    )
                with d2:
                    deboss_inlay_height = to_mm(
                        st.number_input(
                            f"Inlay thickness ({u_label})",
                            key=f"inlay_h_{u_label}",
                            disabled=not deboss_inlay,
                            help="Thickness of the colored filament layer printed at the bottom of the engraved pocket.",
                            **dim_cfg(0.2, 5.0, 0.4, 0.1),
                        )
                    )

            roundness = st.slider(
                "Corner roundness (0 = sharp square corners)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="sg_roundness",
                help="0 produces crisp 90° square corners. 1 rounds the ends into a full pill/stadium shape.",
            )

            b1, b2 = st.columns(2, vertical_alignment="bottom")
            with b1:
                use_bevel = st.checkbox(
                    "Beveled top edges",
                    key="sg_use_bevel",
                    help="Rounds/fillets the top perimeter edge of the sign for a smoother finished look.",
                )
            with b2:
                bevel_radius = to_mm(
                    st.number_input(
                        f"Bevel radius ({u_label})",
                        key=f"bevel_r_{u_label}",
                        disabled=not use_bevel,
                        help="Size of the top-edge fillet/bevel. Automatically clamped so it stays printable.",
                        **dim_cfg(0.2, 10.0, 0.8, 0.2),
                    )
                )

            if signage_batch:
                st.subheader("4. Build plate layout")
                plate_preset = st.selectbox(
                    "Build plate size",
                    list(PLATE_PRESETS.keys()),
                    key="sg_plate_preset",
                    help="Target printer bed dimensions used for auto-fit columns, preview grid, and overflow warnings.",
                )
                plate_w, plate_h = PLATE_PRESETS[plate_preset]
                if plate_preset == "Custom":
                    pl1, pl2 = st.columns(2)
                    with pl1:
                        plate_w = to_mm(
                            st.number_input(
                                f"Plate width ({u_label})",
                                key=f"plate_w_{u_label}",
                                help="Usable width (X) of your printer build plate.",
                                **dim_cfg(50.0, 500.0, 256.0, 10.0),
                            )
                        )
                    with pl2:
                        plate_h = to_mm(
                            st.number_input(
                                f"Plate depth ({u_label})",
                                key=f"plate_h_{u_label}",
                                help="Usable depth (Y) of your printer build plate.",
                                **dim_cfg(50.0, 500.0, 256.0, 10.0),
                            )
                        )

                ly1, ly2, ly3 = st.columns(3)
                with ly1:
                    spacing = to_mm(
                        st.number_input(
                            f"Tag spacing ({u_label})",
                            key=f"spacing_{u_label}",
                            help="Gap between neighboring tags on the build plate.",
                            **dim_cfg(1.0, 40.0, 6.0, 1.0),
                        )
                    )
                with ly2:
                    columns_mode = st.selectbox(
                        "Columns",
                        ["Auto", "Manual"],
                        key="sg_cols_mode",
                        help="Auto fits as many columns as possible across the plate width. Manual sets an exact column count.",
                    )
                with ly3:
                    manual_cols = int(
                        st.number_input(
                            "Count",
                            min_value=1,
                            max_value=20,
                            value=3,
                            step=1,
                            disabled=(columns_mode != "Manual"),
                            key="sg_manual_cols",
                            help="Number of tags per row when Columns is set to Manual.",
                        )
                    )

            st.subheader("5. Colors" if signage_batch else "4. Colors")
            clr1, clr2 = st.columns(2)
            with clr1:
                base_color = st.color_picker(
                    "Base filament color (AMS slot 1)",
                    key="sg_base_color",
                    help="Color assigned to the backing plate (mapped to AMS slot / extruder 1 in the .3mf).",
                )
            with clr2:
                text_color = st.color_picker(
                    "Text filament color (AMS slot 2)",
                    key="sg_text_color",
                    help="Color assigned to the lettering, recessed/flush inlay, and Braille dots (AMS slot / extruder 2).",
                )

            sg_snapshot = {
                "units": u_label,
                "font_size_mm": float(font_size),
                "braille_dot_diameter_mm": float(braille_dot_diameter),
                "braille_dot_height_mm": float(braille_dot_height),
                "braille_gap_mm": float(braille_gap),
                "fixed_width_mm": float(fixed_w),
                "fixed_height_mm": float(fixed_h),
                "margin_x_mm": float(margin_x),
                "margin_y_mm": float(margin_y),
                "base_thickness_mm": float(base_thickness),
                "text_depth_mm": float(text_depth),
                "deboss_inlay_height_mm": float(deboss_inlay_height),
                "bevel_radius_mm": float(bevel_radius),
                "plate_w_mm": float(plate_w),
                "plate_h_mm": float(plate_h),
                "spacing_mm": float(spacing),
                "values": {
                    "sg_mode": mode,
                    "sg_text_align": text_align,
                    "sg_line_spacing": line_spacing,
                    "sg_font": font_choice,
                    "sg_add_braille": add_braille,
                    "sg_br_pos": braille_position,
                    "sg_sizing_mode": sizing_mode,
                    "sg_mount_count": st.session_state["sg_mount_count"],
                    "sg_uniform_size": uniform_size,
                    "sg_style": text_style,
                    "sg_deboss_inlay": deboss_inlay,
                    "sg_roundness": float(roundness),
                    "sg_use_bevel": use_bevel,
                    "sg_plate_preset": plate_preset,
                    "sg_cols_mode": columns_mode,
                    "sg_manual_cols": manual_cols,
                    "sg_base_color": base_color,
                    "sg_text_color": text_color,
                },
            }
            if mounting:
                sg_snapshot["values"]["sg_mount_reference"] = st.session_state["sg_mount_reference"]
                sg_snapshot["mount_diameter_mm"] = mounting.diameter
                field = "edge" if mounting.from_edge else "pitch"
                sg_snapshot[f"mount_{field}_x_mm"] = mounting.horizontal
                if mounting.count == 4:
                    sg_snapshot[f"mount_{field}_y_mm"] = mounting.vertical
            with sg_tpl_slot:
                render_template_expander("signage", sg_snapshot)
        with col_preview:
            st.subheader("3D preview and export")
            show_plate = st.toggle(
                "Show build plate grid",
                value=signage_batch,
                key="sg_show_batch_plate" if signage_batch else "sg_show_single_plate",
                help="Display a reference grid matching the selected printer build plate size in the 3D preview.",
            )

            if not labels:
                st.info(f"Enter 1–{MAX_BATCH_LABELS} labels to preview and export a batch.")
            else:
                with st.spinner("Updating 3D preview..."):
                    try:
                        plate_data = generate_plate_items(
                            labels=tuple(labels),
                            font_name=font_choice,
                            font_size=float(font_size),
                            sizing_mode=sizing_mode or "Auto (text + margins)",
                            fixed_width=float(fixed_w),
                            fixed_height=float(fixed_h),
                            margin_x=float(margin_x),
                            margin_y=float(margin_y),
                            uniform_size=uniform_size,
                            base_thickness=float(base_thickness),
                            text_depth=float(text_depth),
                            text_style=text_style or STYLE_EMBOSSED,
                            deboss_inlay=deboss_inlay,
                            deboss_inlay_height=float(deboss_inlay_height),
                            use_bevel=use_bevel,
                            bevel_radius=float(bevel_radius),
                            roundness=float(roundness),
                            plate_w=float(plate_w),
                            plate_h=float(plate_h),
                            spacing=float(spacing),
                            columns_mode=columns_mode,
                            manual_cols=manual_cols,
                            add_braille=add_braille,
                            braille_position=braille_position,
                            braille_dot_diameter=braille_dot_diameter,
                            braille_dot_height=braille_dot_height,
                            braille_gap=braille_gap,
                            text_align=text_align or "Center",
                            line_spacing=line_spacing,
                            mounting=mounting,
                        )
                    except Exception as exc:
                        st.error(f"Could not generate 3D geometry: {exc}", title="Generation error")
                        plate_data = None

                if plate_data is not None:
                    items = plate_data["items"]
                    st.session_state["sg_reference_size"] = (items[0]["w"], items[0]["h"])
                    total_w = plate_data["total_w"]
                    total_h = plate_data["total_h"]
                    total_z = plate_data["total_z"]

                    render_plate_preview(plate_data, base_color, text_color, show_plate, key="sg")

                    if mounting:
                        x, y = mounting.centers(items[0]["w"], items[0]["h"])[-1]
                        digits = 3 if is_imperial else 2
                        pitch = f"{2 * x / u_scale:.{digits}f}"
                        if mounting.count == 4:
                            pitch += f" × {2 * y / u_scale:.{digits}f}"
                        scope = "First sign · " if signage_batch and not uniform_size else ""
                        st.caption(
                            f"{scope}{mounting.count} holes · Ø {mounting.diameter / u_scale:.{digits}f} {u_label}"
                            f" · {pitch} {u_label} center to center"
                        )

                    m_c1, m_c2, m_c3 = st.columns(3)
                    with m_c1:
                        st.metric("Signs", len(items), border=True)
                    with m_c2:
                        st.metric(f"Footprint ({u_label})", f"{fmt_dim(total_w)} × {fmt_dim(total_h)}", border=True)
                    with m_c3:
                        st.metric(f"Height ({u_label})", fmt_dim(total_z), border=True)

                    if signage_batch:
                        render_plate_fit(plate_data)

                    overflow_issues = plate_data.get("overflow_issues", [])
                    base_overflows = [o for o in overflow_issues if o["severity"] == "error"]
                    bevel_warnings = [o for o in overflow_issues if o["severity"] == "warning"]

                    if base_overflows:
                        sample = base_overflows[0]
                        names = ", ".join(f"`{o['label']}`" for o in base_overflows[:6])
                        extra = f" (+{len(base_overflows) - 6} more)" if len(base_overflows) > 6 else ""
                        what = "Text/Braille" if add_braille else "Text"
                        st.error(
                            f"{what} extends beyond the base on {names}{extra}. "
                            f"Largest content is **{fmt_dim(max(o['content_w'] for o in base_overflows))} × "
                            f"{fmt_dim(max(o['content_h'] for o in base_overflows))} {u_label}** "
                            f"on a **{fmt_dim(sample['base_w'])} × {fmt_dim(sample['base_h'])} {u_label}** base. "
                            "Reduce font size, increase the fixed dimensions, or switch to **Auto (text + margins)**.",
                            title="Text does not fit on base",
                        )
                    elif bevel_warnings:
                        sample = bevel_warnings[0]
                        names = ", ".join(f"`{o['label']}`" for o in bevel_warnings[:6])
                        extra = f" (+{len(bevel_warnings) - 6} more)" if len(bevel_warnings) > 6 else ""
                        what = "Text/Braille" if add_braille else "Text"
                        st.warning(
                            f"{what} extends onto the beveled edge on {names}{extra}. "
                            f"Flat top area is **{fmt_dim(sample['usable_w'])} × {fmt_dim(sample['usable_h'])} {u_label}** "
                            f"(content needs **{fmt_dim(max(o['content_w'] for o in bevel_warnings))} × "
                            f"{fmt_dim(max(o['content_h'] for o in bevel_warnings))} {u_label}**). "
                            "Increase margins/base size or reduce bevel radius.",
                            title="Content overlaps beveled edge",
                            icon=":material/warning:",
                        )

                    render_3mf_actions(items, base_color, text_color)

                    if text_style == STYLE_DEBOSSED and not deboss_inlay:
                        st.info(
                            "Engraved mode cuts a single-color empty cavity into the base. Turn on **Color engraved text (recessed inlay)** to apply the text color.",
                            icon=":material/info:",
                        )
                    elif text_style == STYLE_DEBOSSED and deboss_inlay:
                        actual_depth_mm = min(text_depth, max(0.2, base_thickness - 0.2))
                        actual_inlay_mm = min(deboss_inlay_height, max(0.1, actual_depth_mm - 0.2))
                        recess_mm = max(0.0, actual_depth_mm - actual_inlay_mm)
                        st.info(
                            f"Engraved with a recessed **{fmt_dim(actual_inlay_mm)} {u_label}** colored inlay "
                            f"(**{fmt_dim(recess_mm)} {u_label}** below the top surface). Base uses AMS slot 1 and text uses AMS slot 2.",
                            icon=":material/info:",
                        )
                    else:
                        st.info(
                            "The `.3mf` includes Bambu Studio / OrcaSlicer `Metadata/model_settings.config` and "
                            "`Metadata/project_settings.config` plus standard 3MF `<basematerials>` so base and text "
                            "import as grouped multi-color parts with your chosen colors.",
                            icon=":material/info:",
                        )

if tab_valve.open:
    with tab_valve:
        _init_defaults(
            {
                "vt_mode": "Single",
                "vt_text": "V-01",
                "vt_text_align": "Center",
                "vt_line_spacing": 1.25,
                "vt_font": FONT_OPTIONS[0],
                "vt_style": STYLE_EMBOSSED,
                "vt_deboss_inlay": True,
                "vt_use_bevel": True,
                "vt_plate_preset": "Bambu 256 × 256 mm",
                "vt_cols_mode": "Auto",
                "vt_manual_cols": 4,
                "vt_base_color": "#DC2626",
                "vt_text_color": "#FFFFFF",
            }
        )
        vt_ctrl, vt_preview = st.columns([1.05, 1.35], gap="large")
        with vt_ctrl:
            vt_tpl_slot = st.container()
            st.subheader("1. Valve tag labels")
            vt_mode = st.segmented_control(
                "Generation mode",
                ["Single", "Batch (numbered)", MODE_LABEL_LIST],
                key="vt_mode",
                required=True,
                wrap=True,
                persist_state="session",
            )
            valve_batch = vt_mode != "Single"

            vt_plate_preset = "Bambu 256 × 256 mm"
            vt_plate_w, vt_plate_h = PLATE_PRESETS[vt_plate_preset]
            vt_spacing = 6.0
            vt_cols_mode = "Auto"
            vt_manual_cols = 5

            if valve_batch:
                vt_labels = render_batch_labels("vt", pasted=vt_mode == MODE_LABEL_LIST, valve=True)
            else:
                vt_text_input = live_textarea(
                    label="Tag text",
                    default_value=st.session_state.get("vt_text", "V-01"),
                    key="vt_live_ta",
                    placeholder="Type text... press Enter for a new line (auto-updates)",
                    delay_ms=1000,
                )
                st.session_state["vt_text"] = vt_text_input
                vt_labels = [vt_text_input if vt_text_input.strip() else "V-01"]

            val1, val2 = st.columns([1.4, 1], vertical_alignment="bottom")
            with val1:
                vt_text_align = st.segmented_control(
                    "Justification",
                    ["Left", "Center", "Right"],
                    key="vt_text_align",
                    help="Horizontal alignment for multi-line valve tag text.",
                )
            with val2:
                vt_line_spacing = float(
                    st.number_input(
                        "Line spacing",
                        min_value=0.9,
                        max_value=3.0,
                        step=0.05,
                        format="%.2f",
                        key="vt_line_spacing",
                        help="Vertical spacing multiplier between lines of multi-line text.",
                    )
                )

            vf1, vf2 = st.columns(2)
            with vf1:
                vt_font = st.selectbox("Font family", FONT_OPTIONS, key="vt_font", help="Typeface used to generate the 3D lettering.")
            with vf2:
                vt_font_size = to_mm(
                    st.number_input(
                        f"Font size ({u_label})",
                        key=f"vt_font_size_{u_label}",
                        help="Height of the lettering in the selected unit.",
                        **dim_cfg(2.0, 60.0, 10.0, 0.5),
                    )
                )

            st.subheader("2. Disc and hanging hole")
            vd1, vd2, vd3 = st.columns(3)
            with vd1:
                vt_diameter = to_mm(
                    st.number_input(
                        f"Disc diameter ({u_label})",
                        key=f"vt_dia_{u_label}",
                        help="Outer diameter of the round valve tag disc.",
                        **dim_cfg(15.0, 150.0, 45.0, 1.0),
                    )
                )
            with vd2:
                vt_hole_d = to_mm(
                    st.number_input(
                        f"Hole diameter ({u_label})",
                        key=f"vt_hole_d_{u_label}",
                        help="Diameter of the hanging hole at the top of the disc (for zip ties, ball chains, or wire rings).",
                        **dim_cfg(1.5, 25.0, 4.5, 0.5),
                    )
                )
            with vd3:
                vt_hole_margin = to_mm(
                    st.number_input(
                        f"Hole rim margin ({u_label})",
                        key=f"vt_hole_m_{u_label}",
                        help="Material thickness left between the outer edge of the disc and the hanging hole.",
                        **dim_cfg(1.0, 20.0, 2.5, 0.5),
                    )
                )

            st.subheader("3. Thickness, text style, and bevel")
            vt_style = st.segmented_control(
                "Text style",
                [STYLE_EMBOSSED, STYLE_DEBOSSED, STYLE_FLUSH, STYLE_LAYERED],
                key="vt_style",
                help="Embossed raises text on top. Debossed cuts an engraved pocket (with optional colored floor inlay). Flush inlay fills the pocket level with the top surface. Layered lamacoid puts a solid text-colored sheet underneath the cut-out top layer (zero gaps on tiny text & only 1 filament swap).",
            )

            vt1, vt2 = st.columns(2)
            with vt1:
                vt_base_t = to_mm(
                    st.number_input(
                        f"Base thickness ({u_label})",
                        key=f"vt_base_t_{u_label}",
                        help="Total thickness (Z height) of the valve tag disc.",
                        **dim_cfg(1.0, 30.0, 3.0, 0.2),
                    )
                )
            with vt2:
                vt_text_d = to_mm(
                    st.number_input(
                        f"Text depth / height ({u_label})",
                        key=f"vt_text_d_{u_label}",
                        help="How far embossed text sticks up, or how deep debossed/flush text cuts into the disc.",
                        **dim_cfg(0.2, 15.0, 0.8, 0.2),
                    )
                )

            vt_deboss_inlay = True
            vt_deboss_inlay_h = 0.4
            if vt_style == STYLE_DEBOSSED:
                vdi1, vdi2 = st.columns(2, vertical_alignment="bottom")
                with vdi1:
                    vt_deboss_inlay = st.checkbox(
                        "Color engraved text (recessed inlay)",
                        key="vt_deboss_inlay",
                        help="Keeps the text engraved into the disc with a colored layer at the bottom of the recess. Uncheck for a single-color empty cavity.",
                    )
                with vdi2:
                    vt_deboss_inlay_h = to_mm(
                        st.number_input(
                            f"Inlay thickness ({u_label})",
                            key=f"vt_inlay_h_{u_label}",
                            disabled=not vt_deboss_inlay,
                            help="Thickness of the colored filament layer printed at the bottom of the engraved pocket.",
                            **dim_cfg(0.2, 5.0, 0.4, 0.1),
                        )
                    )

            vb1, vb2 = st.columns(2, vertical_alignment="bottom")
            with vb1:
                vt_use_bevel = st.checkbox(
                    "Beveled top rim",
                    key="vt_use_bevel",
                    help="Rounds/fillets the top outer edge of the disc for a smoother finished look.",
                )
            with vb2:
                vt_bevel_r = to_mm(
                    st.number_input(
                        f"Bevel radius ({u_label})",
                        key=f"vt_bevel_r_{u_label}",
                        disabled=not vt_use_bevel,
                        help="Size of the top-rim fillet/bevel.",
                        **dim_cfg(0.2, 8.0, 0.6, 0.2),
                    )
                )

            if valve_batch:
                st.subheader("4. Build plate layout")
                vt_plate_preset = st.selectbox(
                    "Build plate size",
                    list(PLATE_PRESETS.keys()),
                    key="vt_plate_preset",
                    help="Target printer bed dimensions used for auto-fit columns, preview grid, and overflow warnings.",
                )
                vt_plate_w, vt_plate_h = PLATE_PRESETS[vt_plate_preset]
                if vt_plate_preset == "Custom":
                    vpl1, vpl2 = st.columns(2)
                    with vpl1:
                        vt_plate_w = to_mm(
                            st.number_input(
                                f"Plate width ({u_label})",
                                key=f"vt_plate_w_{u_label}",
                                help="Usable width (X) of your printer build plate.",
                                **dim_cfg(50.0, 500.0, 256.0, 10.0),
                            )
                        )
                    with vpl2:
                        vt_plate_h = to_mm(
                            st.number_input(
                                f"Plate depth ({u_label})",
                                key=f"vt_plate_h_{u_label}",
                                help="Usable depth (Y) of your printer build plate.",
                                **dim_cfg(50.0, 500.0, 256.0, 10.0),
                            )
                        )

                vly1, vly2, vly3 = st.columns(3)
                with vly1:
                    vt_spacing = to_mm(
                        st.number_input(
                            f"Tag spacing ({u_label})",
                            key=f"vt_spacing_{u_label}",
                            help="Gap between neighboring valve tags on the build plate.",
                            **dim_cfg(1.0, 40.0, 6.0, 1.0),
                        )
                    )
                with vly2:
                    vt_cols_mode = st.selectbox(
                        "Columns",
                        ["Auto", "Manual"],
                        key="vt_cols_mode",
                        help="Auto fits as many columns as possible across the plate width. Manual sets an exact column count.",
                    )
                with vly3:
                    vt_manual_cols = int(
                        st.number_input(
                            "Count",
                            min_value=1,
                            max_value=20,
                            value=4,
                            step=1,
                            disabled=(vt_cols_mode != "Manual"),
                            key="vt_manual_cols",
                            help="Number of valve tags per row when Columns is set to Manual.",
                        )
                    )

            st.subheader("5. Colors" if valve_batch else "4. Colors")
            vc1, vc2 = st.columns(2)
            with vc1:
                vt_base_color = st.color_picker(
                    "Disc filament color (AMS slot 1)",
                    key="vt_base_color",
                    help="Color assigned to the round disc (mapped to AMS slot / extruder 1 in the .3mf).",
                )
            with vc2:
                vt_text_color = st.color_picker(
                    "Text filament color (AMS slot 2)",
                    key="vt_text_color",
                    help="Color assigned to the lettering and recessed/flush inlay (AMS slot / extruder 2).",
                )

            vt_snapshot = {
                "units": u_label,
                "font_size_mm": float(vt_font_size),
                "diameter_mm": float(vt_diameter),
                "hole_diameter_mm": float(vt_hole_d),
                "hole_margin_mm": float(vt_hole_margin),
                "base_thickness_mm": float(vt_base_t),
                "text_depth_mm": float(vt_text_d),
                "deboss_inlay_height_mm": float(vt_deboss_inlay_h),
                "bevel_radius_mm": float(vt_bevel_r),
                "plate_w_mm": float(vt_plate_w),
                "plate_h_mm": float(vt_plate_h),
                "spacing_mm": float(vt_spacing),
                "values": {
                    "vt_mode": vt_mode,
                    "vt_text_align": vt_text_align,
                    "vt_line_spacing": vt_line_spacing,
                    "vt_font": vt_font,
                    "vt_style": vt_style,
                    "vt_deboss_inlay": vt_deboss_inlay,
                    "vt_use_bevel": vt_use_bevel,
                    "vt_plate_preset": vt_plate_preset,
                    "vt_cols_mode": vt_cols_mode,
                    "vt_manual_cols": vt_manual_cols,
                    "vt_base_color": vt_base_color,
                    "vt_text_color": vt_text_color,
                },
            }
            with vt_tpl_slot:
                render_template_expander("valve", vt_snapshot)

        with vt_preview:
            st.subheader("3D preview and export")
            vt_show_plate = st.toggle(
                "Show build plate grid",
                value=valve_batch,
                key="vt_show_batch_plate" if valve_batch else "vt_show_single_plate",
                help="Display a reference grid matching the selected printer build plate size in the 3D preview.",
            )

            vt_data = None
            if not vt_labels:
                st.info(f"Enter 1–{MAX_BATCH_LABELS} labels to preview and export a batch.")
            else:
                with st.spinner("Updating 3D preview..."):
                    try:
                        vt_data = generate_valve_plate_items(
                            labels=tuple(vt_labels),
                            font_name=vt_font,
                            font_size=float(vt_font_size),
                            diameter=float(vt_diameter),
                            hole_diameter=float(vt_hole_d),
                            hole_margin=float(vt_hole_margin),
                            base_thickness=float(vt_base_t),
                            text_depth=float(vt_text_d),
                            text_style=vt_style or STYLE_EMBOSSED,
                            deboss_inlay=vt_deboss_inlay,
                            deboss_inlay_height=float(vt_deboss_inlay_h),
                            use_bevel=vt_use_bevel,
                            bevel_radius=float(vt_bevel_r),
                            plate_w=float(vt_plate_w),
                            plate_h=float(vt_plate_h),
                            spacing=float(vt_spacing),
                            columns_mode=vt_cols_mode,
                            manual_cols=vt_manual_cols,
                            text_align=vt_text_align or "Center",
                            line_spacing=vt_line_spacing,
                        )
                    except Exception as exc:
                        st.error(f"Could not generate valve tag geometry: {exc}", title="Generation error")

            if vt_data is not None:
                vt_items = vt_data["items"]
                vt_total_w = vt_data["total_w"]
                vt_total_h = vt_data["total_h"]
                vt_total_z = vt_data["total_z"]

                render_plate_preview(vt_data, vt_base_color, vt_text_color, vt_show_plate, key="vt")

                vm1, vm2, vm3 = st.columns(3)
                with vm1:
                    st.metric("Valve tags", len(vt_items), border=True)
                with vm2:
                    st.metric(f"Footprint ({u_label})", f"{fmt_dim(vt_total_w)} × {fmt_dim(vt_total_h)}", border=True)
                with vm3:
                    st.metric(f"Height ({u_label})", fmt_dim(vt_total_z), border=True)

                if valve_batch:
                    render_plate_fit(vt_data)

                vt_issues = vt_data.get("fit_issues", [])
                vt_errs = [i for i in vt_issues if i["severity"] == "error"]
                vt_warns = [i for i in vt_issues if i["severity"] == "warning"]
                if vt_errs:
                    names = ", ".join(f"`{i['label']}`" for i in vt_errs[:6])
                    extra = f" (+{len(vt_errs) - 6} more)" if len(vt_errs) > 6 else ""
                    reasons = ", ".join(sorted({i["reason"] for i in vt_errs}))
                    st.error(
                        f"Text {reasons} on {names}{extra}. "
                        "Reduce font size or increase the disc diameter.",
                        title="Text does not fit on valve tag",
                    )
                elif vt_warns:
                    names = ", ".join(f"`{i['label']}`" for i in vt_warns[:6])
                    extra = f" (+{len(vt_warns) - 6} more)" if len(vt_warns) > 6 else ""
                    st.warning(
                        f"Text overlaps the beveled rim on {names}{extra}. "
                        "Reduce font size, increase disc diameter, or reduce bevel radius.",
                        title="Text overlaps beveled rim",
                        icon=":material/warning:",
                    )

                render_3mf_actions(vt_items, vt_base_color, vt_text_color, valve=True)
