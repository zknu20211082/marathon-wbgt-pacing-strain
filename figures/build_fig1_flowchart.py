#!/usr/bin/env python3
"""
Fig. 1: study design, cohort selection and principal findings (schematic).

The same drawing is written in four formats to outputs/figures_journal/:
  - Fig1.pdf  vector PDF (Type-42 fonts, no raster images)
  - Fig1.png  600-DPI raster
  - Fig1.svg  layered SVG without clip paths (native <rect>, <text> and <path> elements)
  - Fig1.pptx editable PowerPoint version

Icons are read from assets/fig1_icons_vec/ (vector paths, used for PDF/PNG/SVG) and
assets/fig1_icons/ (PNG, used for the PowerPoint version). Text uses the Comic Sans MS font.
The numbers shown in the boxes are taken from the study outputs (outputs/tables) and are
written into the drawing as fixed labels.

usage: python -I -B -X utf8 figures/build_fig1_flowchart.py
"""

from __future__ import annotations

import re
from html import escape as xml_escape
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

PROJECT_DIR = Path(__file__).resolve().parent.parent
ASSET_DIR = PROJECT_DIR / "assets"
ICON_PNG_DIR = ASSET_DIR / "fig1_icons"
ICON_VEC_DIR = ASSET_DIR / "fig1_icons_vec"
OUT_DIR = PROJECT_DIR / "outputs" / "figures_journal"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W_MM = 174.0
H_MM = 118.0
MM_TO_IN = 1.0 / 25.4
MM_TO_PT = 72.0 / 25.4  # 2.83464567 pt per mm -> SVG viewBox in exact typographical points (493.23 x 334.49)

PPT_W_IN = 13.3333
PPT_SCALE = PPT_W_IN / W_MM
PPT_H_IN = H_MM * PPT_SCALE
PPT_FONT_SCALE = PPT_W_IN / (W_MM * MM_TO_IN)

C = {
    "white": "#FFFFFF",
    "ink": "#162A42",
    "sub": "#3B5266",
    "muted": "#64748B",
    "navy": "#1E3A5F",
    "shadow": "#E2E8F0",
    "shadow_lav": "#E4E0F0",
    "shadow_teal": "#D8E8E4",
    "a_frame": "#29675C",
    "a_bg": "#F3FAF8",
    "a_bd": "#B5D6CE",
    "m_frame": "#554682",
    "m_bg": "#FAF9FE",
    "m_bd": "#CFC8E6",
    "b_tab": "#D96B27",
    "b1_bg": "#FFF6E8",
    "b1_bd": "#E5A96C",
    "b1_pill": "#C84B31",
    "b2_bg": "#ECF7FA",
    "b2_bd": "#6BB7C7",
    "b2_pill": "#166E80",
    "b2_ink": "#095E71",
    "strip_bg": "#F2F6FA",
    "strip_bd": "#CBD5E1",
    "c_tab": "#3574B8",
    "c_bg": "#F2F7FD",
    "c_bd": "#9CC0E8",
    "bar_top": "#2B6CB0",
    "bar_mid": "#4F8FD6",
    "bar_low": "#94A3B8",
    "lav_bg": "#EFEBF9",
    "lav_bd": "#9D8EC7",
    "lav_ink": "#4A3B75",
    "d_tab": "#2B7E54",
    "d_bg": "#F1FAF4",
    "d_bd": "#9ED4B5",
    "d_pill": "#D3F0DF",
    "d_ink": "#1B6840",
    "cream": "#FCE8C3",
    "amber_bg": "#FEF6E4",
    "amber_bd": "#D98A2B",
    "amber_ink": "#8A4B08",
    "coral_bg": "#FDECE8",
    "coral_bd": "#DC8B7A",
    "coral_ink": "#9E331D",
}


def hex_to_rgb(h: str) -> RGBColor:
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


SVG_TOKEN_RE = re.compile(r"([MLQZ])|(-?\d+(?:\.\d+)?)")


def load_vector_icon(name: str) -> Tuple[float, float, List[Tuple[str, str]]]:
    """Load pure-vector traced icon (width_px, height_px, [(fill_hex, svg_d_str), ...])."""
    svg_p = ICON_VEC_DIR / f"{name}.svg"
    tree = ET.parse(svg_p)
    root = tree.getroot()
    vb = [float(v) for v in root.attrib["viewBox"].split()]
    iw, ih = vb[2], vb[3]
    layers = []
    for el in root.iter():
        if el.tag.endswith("path"):
            layers.append((el.attrib["fill"], el.attrib["d"]))
    return iw, ih, layers


def svg_d_to_mpl_path(d_str: str, iw: float, ih: float, x_left: float, y_bot: float, w_mm: float, h_mm: float) -> MplPath:
    """Convert top-down pixel SVG path (M, L, Q, Z) into bottom-up millimeter Matplotlib MplPath."""
    sx = w_mm / iw
    sy = h_mm / ih
    verts = []
    codes = []
    tokens = [m.group(0) for m in SVG_TOKEN_RE.finditer(d_str)]
    i = 0
    while i < len(tokens):
        cmd = tokens[i]
        i += 1
        if cmd == "M":
            px, py = float(tokens[i]), float(tokens[i + 1])
            i += 2
            verts.append((x_left + px * sx, y_bot + (ih - py) * sy))
            codes.append(MplPath.MOVETO)
        elif cmd == "L":
            px, py = float(tokens[i]), float(tokens[i + 1])
            i += 2
            verts.append((x_left + px * sx, y_bot + (ih - py) * sy))
            codes.append(MplPath.LINETO)
        elif cmd == "Q":
            cx, cy = float(tokens[i]), float(tokens[i + 1])
            px, py = float(tokens[i + 2]), float(tokens[i + 3])
            i += 4
            verts.append((x_left + cx * sx, y_bot + (ih - cy) * sy))
            codes.append(MplPath.CURVE3)
            verts.append((x_left + px * sx, y_bot + (ih - py) * sy))
            codes.append(MplPath.CURVE3)
        elif cmd == "Z":
            verts.append((0.0, 0.0))
            codes.append(MplPath.CLOSEPOLY)
    return MplPath(verts, codes)


class TripleCanvas:
    """Simultaneously authors:
       1. Clean, clipPath-free, 100% Pure-Vector Designer SVG (editable in Illustrator, Inkscape, Figma, PowerPoint)
       2. 100% Pure-Vector Matplotlib PDF (0 raster images, Type-42 TrueType Comic Sans MS) + 600-DPI PNG
       3. 100% Native Editable PowerPoint (.pptx)
    """

    def __init__(self):
        mpl.rcParams["pdf.fonttype"] = 42
        mpl.rcParams["ps.fonttype"] = 42
        mpl.rcParams["font.family"] = "sans-serif"
        mpl.rcParams["font.sans-serif"] = ["Comic Sans MS"]

        self.fig = plt.figure(figsize=(W_MM * MM_TO_IN, H_MM * MM_TO_IN), dpi=300, facecolor=C["white"])
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0])
        self.ax.set_xlim(0.0, W_MM)
        self.ax.set_ylim(0.0, H_MM)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

        self.prs = Presentation()
        self.prs.slide_width = Inches(PPT_W_IN)
        self.prs.slide_height = Inches(PPT_H_IN)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        bg = self.slide.background
        bg.fill.solid()
        bg.fill.fore_color.rgb = hex_to_rgb(C["white"])

        self.text_artists: List[Tuple[str, mpl.text.Text]] = []
        self.ppt_obj_count = 0

        # Native clean SVG buffer organized by z-ordered items: List[(z, group_id, xml_string)]
        self.cur_group = "background"
        self.svg_items: List[Tuple[float, str, str]] = []

    def set_group(self, group_id: str):
        self.cur_group = group_id

    @staticmethod
    def _sx(x_mm: float) -> float:
        return x_mm * MM_TO_PT

    @staticmethod
    def _sy(y_mm_top: float) -> float:
        return (H_MM - y_mm_top) * MM_TO_PT

    @staticmethod
    def _slen(d_mm: float) -> float:
        return d_mm * MM_TO_PT

    @staticmethod
    def _px(x_mm: float):
        return Inches(x_mm * PPT_SCALE)

    @staticmethod
    def _py(y_mm_top: float):
        return Inches((H_MM - y_mm_top) * PPT_SCALE)

    @staticmethod
    def _plen(d_mm: float):
        return Inches(d_mm * PPT_SCALE)

    @staticmethod
    def _no_shadow(shape):
        shape.shadow.inherit = False

    def rbox(self, x, y, w, h, fc, ec="none", lw=0.9, r=2.2, shadow_color=None, shadow_dx=0.65, shadow_dy=-0.65, z=2.0):
        if shadow_color is not None:
            self.rbox(x + shadow_dx, y + shadow_dy, w, h, shadow_color, ec="none", lw=0.0, r=r, shadow_color=None, z=z - 0.4)

        # 1. Matplotlib vector patch
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw if ec != "none" else 0.0,
            linestyle="-", zorder=z,
        )
        self.ax.add_patch(p)

        # 2. Clean native SVG <rect> (no clip-path!)
        rx_pt = min(self._slen(r), 0.5 * min(self._slen(w), self._slen(h)))
        stroke_attrs = f' stroke="{ec}" stroke-width="{lw:.2f}"' if (ec != "none" and lw > 0) else ' stroke="none"'
        rect_xml = (
            f'<rect x="{self._sx(x):.2f}" y="{self._sy(y + h):.2f}" '
            f'width="{self._slen(w):.2f}" height="{self._slen(h):.2f}" '
            f'rx="{rx_pt:.2f}" ry="{rx_pt:.2f}" fill="{fc}"{stroke_attrs}/>'
        )
        self.svg_items.append((z, self.cur_group, rect_xml))

        # 3. PowerPoint native rounded rectangle
        sh = self.slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            self._px(x), self._py(y + h), self._plen(w), self._plen(h),
        )
        self._no_shadow(sh)
        adj = min(0.49, max(0.02, r / max(0.1, min(w, h))))
        try:
            sh.adjustments[0] = adj
        except Exception:
            pass
        sh.fill.solid()
        sh.fill.fore_color.rgb = hex_to_rgb(fc)
        if ec == "none" or lw <= 0:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = hex_to_rgb(ec)
            sh.line.width = Pt(lw * 1.45)
        self.ppt_obj_count += 1

    def text(self, x, y, s, color=C["ink"], fontsize=8.4, bold=False, italic=False, ha="center", va="center", box_w=None, box_h=None, linespacing=1.14, z=12.0):
        assert fontsize >= 7.8 - 1e-6, f"Font size {fontsize} < 7.8 pt floor for {s!r}"
        t_obj = self.ax.text(
            x, y, s,
            fontname="Comic Sans MS",
            color=color, fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            fontstyle="italic" if italic else "normal",
            ha=ha, va=va, linespacing=linespacing, zorder=z,
        )
        self.text_artists.append((s, t_obj))

        # 2. Clean native SVG <text> with explicit standard XML attributes (editable everywhere!)
        anchor = {"left": "start", "center": "middle", "right": "end"}[ha]
        fw = "bold" if bold else "normal"
        fst = f' font-style="italic"' if italic else ""
        sx = self._sx(x)
        # Explicit alphabetic baseline calculation (works identically in Illustrator, Inkscape, Figma, PowerPoint, Chrome)
        if va == "center":
            sy = self._sy(y) + fontsize * 0.34
        elif va == "bottom":
            sy = self._sy(y)
        else:
            sy = self._sy(y) + fontsize * 0.78
        txt_xml = (
            f'<text xml:space="preserve" x="{sx:.2f}" y="{sy:.2f}" font-family="Comic Sans MS" '
            f'font-size="{fontsize:.2f}" font-weight="{fw}"{fst} '
            f'fill="{color}" text-anchor="{anchor}">{xml_escape(s)}</text>'
        )
        self.svg_items.append((z, self.cur_group, txt_xml))

        # 3. PowerPoint native textbox
        lines = s.split("\n")
        max_chars = max(len(ln) for ln in lines)
        est_w = box_w if box_w is not None else max(6.0, max_chars * fontsize * 0.27 + 3.4)
        est_h = box_h if box_h is not None else max(4.4, len(lines) * fontsize * 0.44 + 1.8)
        if ha == "center":
            lx = x - est_w / 2.0
        elif ha == "left":
            lx = x - 0.5
        else:
            lx = x - est_w + 0.5
        if va == "center":
            ty = y + est_h / 2.0
        elif va == "bottom":
            ty = y + est_h
        else:
            ty = y + 0.5
        tb = self.slide.shapes.add_textbox(self._px(lx), self._py(ty), self._plen(est_w), self._plen(est_h))
        self._no_shadow(tb)
        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"center": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM, "top": MSO_ANCHOR.TOP}[va]
        align_map = {"center": PP_ALIGN.CENTER, "left": PP_ALIGN.LEFT, "right": PP_ALIGN.RIGHT}
        for idx, ln in enumerate(lines):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.alignment = align_map[ha]
            run = p.add_run()
            run.text = ln
            run.font.name = "Comic Sans MS"
            run.font.size = Pt(fontsize * PPT_FONT_SCALE * 0.91)
            run.font.bold = bold
            run.font.italic = italic
            run.font.color.rgb = hex_to_rgb(color)
        self.ppt_obj_count += 1

    def icon(self, name: str, cx: float, cy: float, max_w_mm: float, max_h_mm: float, z: float = 8.0):
        """Embed 100% pure-vector Bezier icon paths into BOTH SVG and Matplotlib PDF (0 raster pixels!), plus PPTX."""
        iw, ih, layers = load_vector_icon(name)
        ar = iw / float(ih)
        if max_w_mm / max_h_mm > ar:
            h_mm = max_h_mm
            w_mm = h_mm * ar
        else:
            w_mm = max_w_mm
            h_mm = w_mm / ar

        x_left = cx - w_mm / 2.0
        y_bot = cy - h_mm / 2.0

        # 1. Matplotlib pure-vector MplPath patches (makes PDF 100% pure vector with 0 raster images!)
        for idx, (fill_col, d_str) in enumerate(layers):
            mp = svg_d_to_mpl_path(d_str, iw, ih, x_left, y_bot, w_mm, h_mm)
            self.ax.add_patch(PathPatch(mp, facecolor=fill_col, edgecolor="none", lw=0.0, zorder=z + idx * 0.01))

        # 2. Clean native SVG pure-vector <g id="icon_..."> group with clean transform
        tx = self._sx(x_left)
        ty = self._sy(cy + h_mm / 2.0)
        sc_x = self._slen(w_mm) / iw
        sc_y = self._slen(h_mm) / ih
        g_lines = [f'<g id="icon_{name}_{int(cx)}_{int(cy)}" transform="translate({tx:.2f}, {ty:.2f}) scale({sc_x:.5f}, {sc_y:.5f})">']
        for fill_col, d_str in layers:
            g_lines.append(f'  <path fill="{fill_col}" fill-rule="evenodd" d="{d_str}"/>')
        g_lines.append("</g>")
        self.svg_items.append((z, self.cur_group, "\n      ".join(g_lines)))

        # 3. PowerPoint movable transparent icon object
        png_path = ICON_PNG_DIR / f"{name}.png"
        pic = self.slide.shapes.add_picture(
            str(png_path),
            self._px(x_left),
            self._py(cy + h_mm / 2.0),
            width=self._plen(w_mm),
            height=self._plen(h_mm),
        )
        self._no_shadow(pic)
        self.ppt_obj_count += 1

    def triple_chevrons(self, cx: float, cy: float, colors: Tuple[str, str, str], arm_w=1.35, half_h=1.95, step=2.35, stroke_pt=3.2, halo=False, z=10.0):
        if halo:
            self.rbox(cx - step - arm_w - 0.9, cy - half_h - 1.1, 2 * step + 2 * arm_w + 1.8, 2 * half_h + 2.2, C["white"], ec="none", r=1.8, z=z - 0.5)

        offsets = (-step, 0.0, step)
        svg_parts = [f'<g id="chevrons_{int(cx)}_{int(cy)}">']
        for dx, col in zip(offsets, colors):
            x0 = cx + dx - arm_w * 0.5
            x_tip = cx + dx + arm_w * 0.5
            pts = [(x0, cy + half_h), (x_tip, cy), (x0, cy - half_h)]

            # 1. Matplotlib
            path = MplPath(pts, [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO])
            self.ax.add_patch(PathPatch(path, facecolor="none", edgecolor=col, lw=stroke_pt, capstyle="round", joinstyle="round", zorder=z))

            # 2. Native SVG <path>
            d_svg = f"M {self._sx(pts[0][0]):.2f} {self._sy(pts[0][1]):.2f} L {self._sx(pts[1][0]):.2f} {self._sy(pts[1][1]):.2f} L {self._sx(pts[2][0]):.2f} {self._sy(pts[2][1]):.2f}"
            svg_parts.append(
                f'  <path d="{d_svg}" fill="none" stroke="{col}" stroke-width="{stroke_pt:.2f}" stroke-linecap="round" stroke-linejoin="round"/>'
            )

            # 3. PowerPoint native Freeform
            fb = self.slide.shapes.build_freeform(self._px(pts[0][0]), self._py(pts[0][1]))
            fb.add_line_segments([(self._px(pts[1][0]), self._py(pts[1][1])), (self._px(pts[2][0]), self._py(pts[2][1]))], close=False)
            sh = fb.convert_to_shape()
            self._no_shadow(sh)
            sh.fill.background()
            sh.line.color.rgb = hex_to_rgb(col)
            sh.line.width = Pt(stroke_pt * 1.55)
            ln_el = sh.line._get_or_add_ln()
            ln_el.set("cap", "rnd")
            ln_el.append(parse_xml(f'<a:round {nsdecls("a")}/>'))
            self.ppt_obj_count += 1
        svg_parts.append("</g>")
        self.svg_items.append((z, self.cur_group, "\n      ".join(svg_parts)))

    def cartoon_block_arrow(self, cx: float, cy: float, w: float, h: float, direction: str = "right", fc=C["cream"], ec=C["navy"], lw=1.0, z=10.0):
        if direction == "right":
            x0, x_neck, x1 = cx - w / 2.0, cx + w * 0.04, cx + w / 2.0
            sh_h, hh = h * 0.24, h * 0.50
            verts = [
                (x0, cy + sh_h), (x_neck, cy + sh_h), (x_neck, cy + hh),
                (x1, cy),
                (x_neck, cy - hh), (x_neck, cy - sh_h), (x0, cy - sh_h),
            ]
            mso_kind = MSO_SHAPE.RIGHT_ARROW
        elif direction == "down":
            y_top, y_neck, y_bot = cy + h / 2.0, cy - h * 0.04, cy - h / 2.0
            sw, hw = w * 0.24, w * 0.50
            verts = [
                (cx - sw, y_top), (cx + sw, y_top), (cx + sw, y_neck),
                (cx + hw, y_neck), (cx, y_bot), (cx - hw, y_neck), (cx - sw, y_neck),
            ]
            mso_kind = MSO_SHAPE.DOWN_ARROW
        else:
            raise ValueError(direction)

        # 1. Matplotlib
        self.ax.add_patch(Polygon(verts, closed=True, facecolor=C["white"], edgecolor=C["white"], lw=lw + 2.2, joinstyle="round", zorder=z - 0.3))
        self.ax.add_patch(Polygon(verts, closed=True, facecolor=fc, edgecolor=ec, lw=lw, joinstyle="round", zorder=z))

        # 2. Native SVG <polygon> (halo + filled cartoon block arrow)
        pts_str = " ".join(f"{self._sx(vx):.2f},{self._sy(vy):.2f}" for vx, vy in verts)
        arrow_xml = (
            f'<g id="block_arrow_{direction}_{int(cx)}_{int(cy)}">\n'
            f'        <polygon points="{pts_str}" fill="{C["white"]}" stroke="{C["white"]}" stroke-width="{lw + 2.2:.2f}" stroke-linejoin="round"/>\n'
            f'        <polygon points="{pts_str}" fill="{fc}" stroke="{ec}" stroke-width="{lw:.2f}" stroke-linejoin="round"/>\n'
            f'      </g>'
        )
        self.svg_items.append((z, self.cur_group, arrow_xml))

        # 3. PowerPoint native block arrow
        sh = self.slide.shapes.add_shape(mso_kind, self._px(cx - w / 2.0), self._py(cy + h / 2.0), self._plen(w), self._plen(h))
        self._no_shadow(sh)
        sh.fill.solid()
        sh.fill.fore_color.rgb = hex_to_rgb(fc)
        sh.line.color.rgb = hex_to_rgb(ec)
        sh.line.width = Pt(lw * 1.45)
        ln_el = sh.line._get_or_add_ln()
        ln_el.append(parse_xml(f'<a:round {nsdecls("a")}/>'))
        self.ppt_obj_count += 1

    def export_clean_native_svg(self, out_path: Path):
        """Write 100% pure-vector, clipPath-free, layered Designer SVG."""
        vw = self._slen(W_MM)
        vh = self._slen(H_MM)
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W_MM:.1f}mm" height="{H_MM:.1f}mm" viewBox="0 0 {vw:.2f} {vh:.2f}">',
            f'  <rect id="canvas_bg" x="0" y="0" width="{vw:.2f}" height="{vh:.2f}" fill="#FFFFFF"/>',
        ]
        # Group items by semantic panel layer while preserving exact z-order within each panel!
        group_order = ["panel_a", "bridge", "hero_frame", "panel_b", "panel_c", "panel_d"]
        for gid in group_order:
            g_items = sorted([it for it in self.svg_items if it[1] == gid], key=lambda x: x[0])
            if not g_items:
                continue
            lines.append(f'  <g id="{gid}">')
            for _, _, xml_str in g_items:
                lines.append(f"    {xml_str}")
            lines.append("  </g>")
        lines.append("</svg>\n")
        out_path.write_text("\n".join(lines), encoding="utf-8")

    def verify_zero_text_overlaps(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        bboxes_mm = []
        for label, artist in self.text_artists:
            bb_px = artist.get_window_extent(renderer=renderer)
            (x0, y0), (x1, y1) = inv.transform([[bb_px.x0, bb_px.y0], [bb_px.x1, bb_px.y1]])
            bboxes_mm.append((label, x0 + 0.15, y0 + 0.15, x1 - 0.15, y1 - 0.15))

        overlaps = []
        for i in range(len(bboxes_mm)):
            s1, ax0, ay0, ax1, ay1 = bboxes_mm[i]
            assert ax0 >= 0.5 and ax1 <= W_MM - 0.5 and ay0 >= 0.5 and ay1 <= H_MM - 0.5, f"Out of bounds: {s1!r}"
            for j in range(i + 1, len(bboxes_mm)):
                s2, bx0, by0, bx1, by1 = bboxes_mm[j]
                if ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0:
                    overlaps.append((s1, s2))
        assert not overlaps, f"TEXT OVERLAP DETECTED: {overlaps}"
        print(f"  [BBOX OVERLAP CHECK PASS] {len(bboxes_mm)} text objects verified with 0 overlaps!")

    def save_all(self):
        self.verify_zero_text_overlaps()

        pdf_out = OUT_DIR / "Fig1.pdf"
        png_out = OUT_DIR / "Fig1.png"
        svg_out = OUT_DIR / "Fig1.svg"
        pptx_out = OUT_DIR / "Fig1.pptx"

        # 1. Layered SVG without clip paths
        self.export_clean_native_svg(svg_out)

        # 2. Vector PDF (no raster images) + 600-DPI PNG
        self.fig.savefig(pdf_out, format="pdf", facecolor=C["white"], dpi=600)
        self.fig.savefig(png_out, format="png", facecolor=C["white"], dpi=600)
        plt.close(self.fig)

        # 3. Editable PowerPoint version
        self.prs.save(str(pptx_out))

        svg_txt = svg_out.read_text(encoding="utf-8")
        assert "clip-path" not in svg_txt and "<clipPath" not in svg_txt, "Found clipPath in SVG!"
        assert "<image" not in svg_txt, "Found raster <image> in SVG!"
        print("Fig. 1 exported:")
        for p in (pdf_out, png_out, svg_out, pptx_out):
            print(f"  {p.relative_to(PROJECT_DIR)} ({p.stat().st_size/1024:.1f} KB)")
        print(f"  {self.ppt_obj_count} editable PowerPoint objects")


def build():
    cv = TripleCanvas()

    # =========================================================================
    # 1. LEFT PILLAR a — STUDY COHORT
    # =========================================================================
    cv.set_group("panel_a")
    cv.rbox(1.8, 2.4, 40.8, 109.6, C["a_bg"], ec=C["a_frame"], lw=1.35, r=3.0, z=1)
    cv.rbox(4.8, 108.6, 34.8, 6.8, C["a_frame"], ec=C["white"], lw=0.9, r=3.1, z=9)
    cv.text(22.2, 112.0, "a  Study cohort", color=C["white"], fontsize=10.0, bold=True, box_w=33.5, z=12)

    cv.rbox(3.8, 88.0, 36.8, 17.4, C["white"], ec=C["a_bd"], lw=0.85, r=2.2, shadow_color=C["shadow_teal"], z=3)
    cv.icon("ico_archive", 9.2, 96.7, 8.0, 9.8, z=7)
    cv.text(14.3, 99.6, "Pace Notes", color=C["ink"], fontsize=9.1, bold=True, ha="left", box_w=25.0)
    cv.text(14.3, 93.4, "8.13M records", color=C["sub"], fontsize=8.4, ha="left", box_w=25.0)

    cv.cartoon_block_arrow(22.2, 84.9, 5.2, 4.2, direction="down", fc=C["cream"], ec=C["navy"], lw=0.9, z=10)

    cv.rbox(4.4, 64.4, 35.6, 17.4, C["white"], ec=C["a_bd"], lw=0.85, r=2.2, shadow_color=C["shadow_teal"], z=3)
    cv.icon("ico_sieve", 9.6, 73.1, 7.6, 9.4, z=7)
    cv.text(14.5, 76.0, "QA & Weather", color=C["ink"], fontsize=9.0, bold=True, ha="left", box_w=24.5)
    cv.text(14.5, 69.8, "5.33M matched", color=C["sub"], fontsize=8.4, ha="left", box_w=24.5)

    cv.cartoon_block_arrow(22.2, 61.3, 5.2, 4.2, direction="down", fc=C["cream"], ec=C["navy"], lw=0.9, z=10)

    cv.rbox(3.8, 5.0, 36.8, 53.2, C["white"], ec=C["a_frame"], lw=0.95, r=2.4, shadow_color=C["shadow_teal"], z=3)
    cv.icon("ico_cohort", 9.0, 51.0, 7.8, 7.6, z=7)
    cv.text(13.9, 53.4, "Final Cohort", color=C["ink"], fontsize=9.1, bold=True, ha="left", box_w=25.0)
    cv.text(13.9, 47.8, "263 eds · 32 cities", color=C["sub"], fontsize=8.0, ha="left", box_w=25.0)

    cv.rbox(5.5, 26.8, 33.4, 16.4, C["b1_bg"], ec=C["b1_bd"], lw=0.8, r=2.0, z=4)
    cv.text(22.2, 38.0, "4.96M finishes", color=C["ink"], fontsize=8.7, bold=True, box_w=31.0)
    cv.text(22.2, 31.4, "Recreational runs", color=C["sub"], fontsize=8.0, box_w=31.0)

    cv.rbox(5.5, 7.2, 33.4, 16.8, C["b2_bg"], ec=C["b2_bd"], lw=0.8, r=2.0, z=4)
    cv.text(22.2, 18.8, "1.37M repeats", color=C["ink"], fontsize=8.7, bold=True, box_w=31.0)
    cv.text(22.2, 12.0, "481k runner×city", color=C["sub"], fontsize=8.0, box_w=31.0)

    # =========================================================================
    # 2. BRIDGE & RIGHT HERO OUTER FRAME
    # =========================================================================
    cv.set_group("bridge")
    cv.triple_chevrons(46.0, 57.2, ("#BCE0DB", "#64B0A4", "#29675C"), arm_w=1.20, half_h=2.15, step=1.55, stroke_pt=2.6, halo=False, z=10)

    cv.set_group("hero_frame")
    cv.rbox(49.4, 2.4, 122.8, 109.6, C["m_bg"], ec=C["m_frame"], lw=1.35, r=3.0, z=1)
    cv.rbox(63.8, 108.6, 94.0, 6.8, C["m_frame"], ec=C["white"], lw=0.9, r=3.1, z=9)
    cv.text(110.8, 112.0, "Dynamic Course WBGT & Pacing Strain", color=C["white"], fontsize=10.2, bold=True, box_w=91.0, z=12)

    # =========================================================================
    # 3. HERO TOP MODULE b — HIDDEN ON-COURSE HEAT & CONTINUOUS PACING STRAIN
    # =========================================================================
    cv.set_group("panel_b")
    cv.rbox(51.6, 52.8, 118.2, 52.6, C["white"], ec=C["m_bd"], lw=0.9, r=2.6, shadow_color=C["shadow_lav"], z=2.5)
    cv.rbox(53.4, 98.8, 55.0, 5.6, C["b_tab"], ec="none", r=2.6, z=6)
    cv.text(80.9, 101.6, "b  Hidden on-course strain", color=C["white"], fontsize=9.1, bold=True, box_w=53.0)

    cv.rbox(53.4, 66.6, 56.2, 30.4, C["b1_bg"], ec=C["b1_bd"], lw=0.95, r=2.3, shadow_color=C["shadow"], z=4)
    cv.icon("ico_flags", 59.0, 91.2, 8.2, 7.6, z=7)
    cv.text(64.6, 91.4, "Green", color="#237A4B", fontsize=8.9, bold=True, ha="left", box_w=13.0)
    cv.triple_chevrons(79.6, 91.4, ("#F7D098", "#EC9346", "#C84B31"), arm_w=1.15, half_h=1.65, step=1.85, stroke_pt=2.5, halo=False, z=9)
    cv.text(84.6, 91.4, "Yellow/Red", color=C["b1_pill"], fontsize=8.9, bold=True, ha="left", box_w=23.5)

    cv.rbox(55.6, 76.8, 23.4, 9.4, C["b1_pill"], ec="none", r=4.4, z=6)
    cv.text(67.3, 81.5, "30.3%", color=C["white"], fontsize=13.4, bold=True, box_w=22.0)
    cv.text(81.0, 84.0, "of 4.67M Green", color=C["ink"], fontsize=8.5, bold=True, ha="left", box_w=27.5)
    cv.text(81.0, 78.6, "starts (<18 °C)", color=C["sub"], fontsize=8.2, ha="left", box_w=27.5)
    cv.text(81.5, 70.6, "All finishes: +4.96 °C mean rise", color=C["amber_ink"], fontsize=8.2, bold=True, box_w=52.0)

    cv.rbox(111.6, 66.6, 56.2, 30.4, C["b2_bg"], ec=C["b2_bd"], lw=0.95, r=2.3, shadow_color=C["shadow"], z=4)
    cv.icon("ico_wbgt", 117.2, 91.2, 7.6, 7.8, z=7)
    cv.text(122.6, 91.4, "Within-runner LRPD25", color=C["ink"], fontsize=8.9, bold=True, ha="left", box_w=43.5)

    cv.rbox(113.6, 76.8, 32.8, 9.4, C["b2_pill"], ec="none", r=4.4, z=6)
    cv.text(130.0, 81.5, "+1.55 pp/°C", color=C["white"], fontsize=12.2, bold=True, box_w=31.2)
    cv.text(148.0, 84.0, "95% CI", color=C["b2_ink"], fontsize=8.3, bold=True, ha="left", box_w=18.5)
    cv.text(148.0, 78.6, "1.29–1.81", color=C["sub"], fontsize=8.2, ha="left", box_w=19.0)
    cv.text(139.7, 70.6, "Continuous · no 18 °C break", color=C["b2_ink"], fontsize=8.2, bold=True, box_w=52.0)

    cv.rbox(53.4, 54.6, 114.4, 10.0, C["strip_bg"], ec=C["strip_bd"], lw=0.8, r=2.0, z=4)
    cv.icon("ico_era5", 58.0, 59.6, 6.2, 5.8, z=7)
    cv.text(62.0, 59.6, "ERA5", color=C["ink"], fontsize=8.3, bold=True, ha="left", box_w=11.5)
    cv.cartoon_block_arrow(75.2, 59.6, 4.8, 3.3, direction="right", fc=C["cream"], ec=C["navy"], lw=0.85, z=9)
    cv.text(79.4, 59.6, "Liljegren", color=C["ink"], fontsize=8.3, bold=True, ha="left", box_w=17.0)

    cv.icon("ico_metar", 100.4, 59.6, 5.4, 6.4, z=7)
    cv.text(104.0, 59.6, "METAR r = 0.93", color=C["d_ink"], fontsize=8.2, bold=True, ha="left", box_w=28.0)

    cv.icon("ico_pacing", 137.2, 59.6, 6.8, 5.8, z=7)
    cv.text(141.6, 59.6, "10–20 km split", color=C["bar_top"], fontsize=8.2, bold=True, ha="left", box_w=25.5)

    # =========================================================================
    # 4. BOTTOM-LEFT BENTO SUB-PANEL c — PREDICTION BARS & CLINICAL BOUNDARY
    # =========================================================================
    cv.set_group("panel_c")
    cv.rbox(51.6, 5.0, 55.2, 44.8, C["c_bg"], ec=C["c_bd"], lw=0.95, r=2.5, shadow_color=C["shadow_lav"], z=2.5)
    cv.rbox(53.4, 43.0, 47.6, 5.4, C["c_tab"], ec="none", r=2.5, z=6)
    cv.text(77.2, 45.7, "c  Prediction & scope", color=C["white"], fontsize=8.9, bold=True, box_w=45.6)

    cv.rbox(53.4, 24.4, 51.6, 17.2, C["white"], ec=C["c_bd"], lw=0.75, r=1.9, z=4)
    cv.text(55.2, 38.8, "Edition LRPD25 (LCO R²)", color=C["ink"], fontsize=8.3, bold=True, ha="left", box_w=47.6)

    bars = [
        ("4-feature suite", 0.44, 13.0, C["bar_top"], True, 34.0),
        ("Dynamic WBGT", 0.43, 12.7, C["bar_mid"], True, 30.2),
        ("Start WBGT", 0.21, 6.2, C["bar_low"], False, 26.4),
    ]
    for lbl, val, bw, bcol, is_b, by in bars:
        cv.text(55.2, by, lbl, color=C["ink"] if is_b else C["sub"], fontsize=8.0, bold=is_b, ha="left", box_w=26.5)
        cv.rbox(82.4, by - 1.25, bw, 2.5, bcol, ec="none", r=1.0, z=6)
        cv.text(82.4 + bw + 1.0, by, f"{val:.2f}", color=bcol if is_b else C["sub"], fontsize=8.1, bold=is_b, ha="left", box_w=9.2)

    cv.rbox(53.4, 17.2, 51.6, 5.6, C["lav_bg"], ec=C["lav_bd"], lw=0.75, r=1.9, z=4)
    cv.text(79.2, 20.0, "Individual AUC 0.61 (modest)", color=C["lav_ink"], fontsize=8.1, bold=True, box_w=49.6)

    cv.rbox(53.4, 6.6, 51.6, 9.0, C["amber_bg"], ec=C["amber_bd"], lw=0.85, r=1.9, z=4)
    cv.icon("ico_clinical", 57.6, 11.1, 6.6, 6.8, z=7)
    cv.text(62.0, 13.1, "Layer-1 pacing only", color=C["amber_ink"], fontsize=8.1, bold=True, ha="left", box_w=41.2)
    cv.text(62.0, 8.9, "Separate EHS/cardiac (L2/3)", color=C["sub"], fontsize=7.9, ha="left", box_w=41.8)

    # =========================================================================
    # 5. BOTTOM-RIGHT BENTO SUB-PANEL d — SCHEDULING & CMIP6 ADAPTATION LIMITS
    # =========================================================================
    cv.set_group("panel_d")
    cv.rbox(109.2, 5.0, 60.6, 44.8, C["d_bg"], ec=C["d_bd"], lw=0.95, r=2.5, shadow_color=C["shadow_lav"], z=2.5)
    cv.rbox(111.0, 43.0, 55.4, 5.4, C["d_tab"], ec="none", r=2.5, z=6)
    cv.text(138.7, 45.7, "d  Adaptation & 2041–60", color=C["white"], fontsize=8.9, bold=True, box_w=53.5)

    cv.rbox(111.0, 24.8, 57.0, 16.8, C["white"], ec=C["d_bd"], lw=0.75, r=1.9, z=4)
    cv.icon("ico_dawn", 116.4, 35.8, 8.2, 7.0, z=7)
    cv.text(121.8, 38.4, "98 warm races", color=C["ink"], fontsize=8.4, bold=True, ha="left", box_w=25.5)
    cv.rbox(146.4, 35.8, 20.0, 4.8, C["d_pill"], ec="none", r=2.0, z=5)
    cv.text(156.4, 38.2, "−400 / 10k", color=C["d_ink"], fontsize=8.0, bold=True, box_w=19.0)
    cv.text(121.8, 33.4, "Dawn start (≥06:00) LRPD25", color=C["sub"], fontsize=7.9, ha="left", box_w=44.5)
    cv.rbox(112.4, 26.0, 54.2, 4.8, C["coral_bg"], ec="none", r=1.4, z=5)
    cv.text(139.5, 28.4, "Slow-first narrows pace gap", color=C["coral_ink"], fontsize=8.0, bold=True, box_w=52.0)

    cv.rbox(111.0, 6.6, 57.0, 16.8, C["white"], ec=C["d_bd"], lw=0.75, r=1.9, z=4)
    cv.icon("ico_cmip6", 116.4, 17.6, 7.6, 7.6, z=7)
    cv.text(121.8, 20.2, "CMIP6 lowlands", color=C["ink"], fontsize=8.4, bold=True, ha="left", box_w=27.5)
    cv.rbox(150.0, 17.6, 16.4, 4.8, C["d_pill"], ec="none", r=2.0, z=5)
    cv.text(158.2, 20.0, "50–62%", color=C["d_ink"], fontsize=8.1, bold=True, box_w=15.0)
    cv.text(121.8, 15.2, "early-start heat offset", color=C["sub"], fontsize=8.0, ha="left", box_w=36.0)
    cv.rbox(112.4, 7.8, 54.2, 4.8, C["amber_bg"], ec="none", r=1.4, z=5)
    cv.text(139.5, 10.2, "4-wk: <4 °C · Tropics unmitigated", color=C["amber_ink"], fontsize=7.9, bold=True, box_w=53.0)

    cv.save_all()


if __name__ == "__main__":
    build()
