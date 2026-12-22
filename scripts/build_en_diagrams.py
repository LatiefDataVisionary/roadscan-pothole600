import html
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE_DIR = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = BASE_DIR / "docs" / "diagrams"
OUT_PNG_DIR = DIAGRAMS_DIR / "en"
OUT_DRAWIO = DIAGRAMS_DIR / "Architecture_Methodology_Pothole600_EN.drawio"


def build_drawio_xml(sheets: list[dict]) -> ET.ElementTree:
    """Create a clean, editable monochrome draw.io XML file with all English sheets."""
    mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device")
    for sheet in sheets:
        diagram = ET.SubElement(mxfile, "diagram", id=sheet["id"], name=sheet["name"])
        model = ET.SubElement(
            diagram,
            "mxGraphModel",
            dx="1200",
            dy="800",
            grid="1",
            gridSize="10",
            guides="1",
            tooltips="1",
            connect="1",
            arrows="1",
            fold="1",
            page="1",
            pageScale="1",
            pageWidth=str(sheet["w"]),
            pageHeight=str(sheet["h"]),
            background="#ffffff",
        )
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")

        for node in sheet["nodes"]:
            if node.get("type") == "text":
                style = (
                    "text;html=1;align=left;verticalAlign=middle;resizable=0;"
                    "points=[];autosize=1;strokeColor=none;fillColor=none;"
                    "fontFamily=Helvetica;fontSize=14;fontStyle=3;fontColor=#111111;"
                )
            else:
                fill = node.get("fill", "#ffffff")
                font_color = "#ffffff" if fill == "#111111" else "#111111"
                stroke = "#111111"
                style = (
                    f"rounded=1;whiteSpace=wrap;html=1;arcSize=10;"
                    f"fillColor={fill};strokeColor={stroke};strokeWidth=1.6;"
                    f"fontColor={font_color};fontFamily=Helvetica;fontSize=12;"
                )
            label_html = f"<b>{html.escape(node['title'])}</b>"
            if node.get("sub"):
                sub_lines = "<br/>".join(html.escape(line) for line in node["sub"].split("\n"))
                label_html += f"<br/>{sub_lines}"

            cell = ET.SubElement(
                root,
                "mxCell",
                id=node["id"],
                value=label_html,
                style=style,
                vertex="1",
                parent="1",
            )
            ET.SubElement(
                cell,
                "mxGeometry",
                x=str(node["x"]),
                y=str(node["y"]),
                width=str(node["w"]),
                height=str(node["h"]),
                **{"as": "geometry"},
            )

        for idx, edge in enumerate(sheet["edges"], start=1):
            style = (
                "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;"
                "jettySize=auto;html=1;strokeColor=#111111;strokeWidth=1.5;"
                "endArrow=classic;endFill=1;fontFamily=Helvetica;fontSize=11;"
                "fontStyle=2;labelBackgroundColor=#ffffff;"
            )
            if edge.get("dashed"):
                style += "dashed=1;"
            cell = ET.SubElement(
                root,
                "mxCell",
                id=f"{sheet['id']}_e{idx}",
                value=html.escape(edge.get("label", "")),
                style=style,
                edge="1",
                parent="1",
                source=edge["src"],
                target=edge["dst"],
            )
            ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})

    return ET.ElementTree(mxfile)


def render_sheet_png(sheet: dict, out_path: Path) -> None:
    """Render a diagram sheet to a crisp, high-DPI monochrome PNG."""
    pw, ph = sheet["w"], sheet["h"]
    fig, ax = plt.subplots(figsize=(pw / 100.0, ph / 100.0), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)  # Top-down coordinates matching draw.io
    ax.axis("off")

    nodes_by_id = {n["id"]: n for n in sheet["nodes"]}

    # Optional subtle title header
    if sheet.get("header"):
        ax.text(
            pw / 2,
            24,
            sheet["header"],
            ha="center",
            va="center",
            fontsize=13.5,
            fontweight="bold",
            fontfamily="DejaVu Sans",
            color="#111111",
        )

    def draw_ortho_arrow(pts: list[tuple[float, float]], dashed: bool = False, label: str = "", label_xy=None):
        ls = (0, (4, 3)) if dashed else "-"
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs[:-1], ys[:-1], color="#111111", lw=1.45, ls=ls, zorder=1)
            arrow = FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.45,
                linestyle=ls,
                color="#111111",
                shrinkA=0,
                shrinkB=1,
                zorder=2,
            )
            ax.add_patch(arrow)
        if label:
            lx, ly = label_xy if label_xy else ((pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2)
            ax.text(
                lx,
                ly,
                label,
                ha="center",
                va="center",
                fontsize=8.5,
                fontstyle="italic",
                fontfamily="DejaVu Sans",
                color="#111111",
                bbox=dict(boxstyle="square,pad=0.22", facecolor="#ffffff", edgecolor="none"),
                zorder=5,
            )

    # Draw custom routed edges first so boxes sit cleanly on top
    for e in sheet["edges"]:
        s = nodes_by_id[e["src"]]
        t = nodes_by_id[e["dst"]]
        route = e.get("route", "auto")
        if route == "pts":
            pts = e["pts"]
        elif route == "down":
            sx = s["x"] + s["w"] / 2
            sy = s["y"] + s["h"]
            tx = t["x"] + t["w"] / 2
            ty = t["y"]
            if abs(sx - tx) < 1.0:
                pts = [(sx, sy), (tx, ty)]
            else:
                my = e.get("my", (sy + ty) / 2)
                pts = [(sx, sy), (sx, my), (tx, my), (tx, ty)]
        elif route == "right":
            sx = s["x"] + s["w"]
            sy = s["y"] + s["h"] / 2
            tx = t["x"]
            ty = t["y"] + t["h"] / 2
            if abs(sy - ty) < 1.0:
                pts = [(sx, sy), (tx, ty)]
            else:
                mx = e.get("mx", (sx + tx) / 2)
                pts = [(sx, sy), (mx, sy), (mx, ty), (tx, ty)]
        elif route == "up":
            sx = s["x"] + s["w"] / 2
            sy = s["y"]
            tx = t["x"] + t["w"] / 2
            ty = t["y"] + t["h"]
            pts = [(sx, sy), (tx, ty)]
        elif route == "skip_top":
            sx = s["x"] + s["w"] / 2
            sy = s["y"]
            tx = t["x"] + t["w"] / 2
            ty = t["y"]
            top_y = min(sy, ty) - 34
            pts = [(sx, sy), (sx, top_y), (tx, top_y), (tx, ty)]
        elif route == "left_branch":
            sx = s["x"]
            sy = s["y"] + s["h"] / 2
            tx = t["x"]
            ty = t["y"] + t["h"] / 2
            pts = [(sx, sy), (sx - 24, sy), (sx - 24, ty), (tx, ty)]
        else:
            sx = s["x"] + s["w"] / 2
            sy = s["y"] + s["h"]
            tx = t["x"] + t["w"] / 2
            ty = t["y"]
            pts = [(sx, sy), (tx, ty)]

        draw_ortho_arrow(
            pts,
            dashed=e.get("dashed", False),
            label=e.get("label", ""),
            label_xy=e.get("label_xy"),
        )

    # Draw boxes / labels
    for n in sheet["nodes"]:
        if n.get("type") == "text":
            ax.text(
                n["x"],
                n["y"] + n["h"] / 2,
                n["title"],
                ha="left",
                va="center",
                fontsize=11.0,
                fontweight="bold",
                fontstyle="italic",
                fontfamily="DejaVu Sans",
                color="#111111",
                zorder=4,
            )
            continue

        fill = n.get("fill", "#ffffff")
        fg = "#ffffff" if fill == "#111111" else "#111111"
        box = FancyBboxPatch(
            (n["x"], n["y"]),
            n["w"],
            n["h"],
            boxstyle="round,pad=0,rounding_size=7",
            facecolor=fill,
            edgecolor="#111111",
            linewidth=1.55,
            zorder=3,
        )
        ax.add_patch(box)

        cx = n["x"] + n["w"] / 2
        cy = n["y"] + n["h"] / 2
        sub = n.get("sub", "")
        if sub:
            lines = sub.split("\n")
            title_y = cy - (len(lines) * 8.2)
            ax.text(
                cx,
                title_y,
                n["title"],
                ha="center",
                va="center",
                fontsize=n.get("title_fs", 9.6),
                fontweight="bold",
                fontfamily="DejaVu Sans",
                color=fg,
                zorder=4,
            )
            ax.text(
                cx,
                cy + 8.5,
                sub,
                ha="center",
                va="center",
                fontsize=n.get("sub_fs", 8.2),
                fontfamily="DejaVu Sans",
                color="#e4e4e7" if fill == "#111111" else "#27272a",
                linespacing=1.38,
                zorder=4,
            )
        else:
            ax.text(
                cx,
                cy,
                n["title"],
                ha="center",
                va="center",
                fontsize=n.get("title_fs", 9.8),
                fontweight="bold",
                fontfamily="DejaVu Sans",
                color=fg,
                zorder=4,
            )

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(out_path, dpi=200, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


SHEETS = [
    {
        "id": "tab1",
        "name": "Research Methodology",
        "file": "01_research_methodology.png",
        "header": "End-to-End Experimental Methodology — Pothole-600 Segmentation",
        "w": 1060,
        "h": 650,
        "nodes": [
            {"id": "n1", "x": 380, "y": 54, "w": 300, "h": 58, "fill": "#111111", "title": "Pothole-600 Dataset", "sub": "240 Train  |  180 Validation  |  180 Test"},
            {"id": "n2", "x": 380, "y": 144, "w": 300, "h": 58, "fill": "#f4f4f5", "title": "EDA & Integrity Audit (NB 00)", "sub": "MD5, dHash Leakage Check, TDisp_G Stats"},
            {"id": "n3", "x": 380, "y": 234, "w": 300, "h": 58, "fill": "#f4f4f5", "title": "Preprocessing & Augmentation", "sub": "384x384 Resize, Normalization, Albumentations"},
            {"id": "p1", "x": 45, "y": 346, "w": 215, "h": 68, "title": "Track 1 (NB 01)", "sub": "SimpleCNN & U-Net Scratch\n(Baselines from Scratch)"},
            {"id": "p2", "x": 295, "y": 346, "w": 215, "h": 68, "title": "Track 2 (NB 02)", "sub": "U-Net ResNet-34 (RGB)\nFrozen vs. Fine-Tuning"},
            {"id": "p3", "x": 545, "y": 346, "w": 215, "h": 68, "title": "Track 3 (NB 03)", "sub": "DeepLabV3+ EffNet-B2\n(RGB, 8.64M Params)"},
            {"id": "p4", "x": 795, "y": 346, "w": 225, "h": 68, "title": "Track 4 (NB 04)", "sub": "Multimodal 4-Ch U-Net\n(RGB + TDisp_G Disparity)"},
            {"id": "n5", "x": 270, "y": 462, "w": 520, "h": 66, "fill": "#f4f4f5", "title": "Unified Evaluation & Soft-Voting Ensemble (NB 05)", "sub": "Fair 180-Image Test Benchmark, IoU, Dice, Precision, Recall & Error Analysis"},
            {"id": "n6", "x": 270, "y": 556, "w": 520, "h": 64, "fill": "#111111", "title": "Reproducibility Verification (NB 06) & ONNX Web Deployment", "sub": "Full Rerun (SEED = 42), Latency Audit, HF Spaces ZeroGPU + Vercel Next.js"},
        ],
        "edges": [
            {"src": "n1", "dst": "n2", "route": "down"},
            {"src": "n2", "dst": "n3", "route": "down"},
            {"src": "n3", "dst": "p1", "route": "down", "my": 318},
            {"src": "n3", "dst": "p2", "route": "down", "my": 318},
            {"src": "n3", "dst": "p3", "route": "down", "my": 318},
            {"src": "n3", "dst": "p4", "route": "down", "my": 318},
            {"src": "p1", "dst": "n5", "route": "down", "my": 438},
            {"src": "p2", "dst": "n5", "route": "down", "my": 438},
            {"src": "p3", "dst": "n5", "route": "down", "my": 438},
            {"src": "p4", "dst": "n5", "route": "down", "my": 438},
            {"src": "n5", "dst": "n6", "route": "down"},
        ],
    },
    {
        "id": "tab2",
        "name": "Baseline CNN and UNet Scratch",
        "file": "02_baseline_cnn_unet_scratch.png",
        "header": "Baseline Architectures from Scratch (NB 01)",
        "w": 960,
        "h": 510,
        "nodes": [
            {"id": "lbl1", "type": "text", "x": 50, "y": 56, "w": 240, "h": 30, "title": "SimpleCNN_Scratch (0.56M)"},
            {"id": "b_in", "x": 50, "y": 108, "w": 145, "h": 62, "fill": "#f4f4f5", "title": "RGB Input", "sub": "3 x 384 x 384"},
            {"id": "b_enc", "x": 235, "y": 98, "w": 235, "h": 82, "title": "4-Stage Encoder", "sub": "Conv 3x3 + BN + ReLU + MaxPool\n(32 -> 64 -> 128 -> 256)"},
            {"id": "b_dec", "x": 510, "y": 98, "w": 235, "h": 82, "title": "4-Stage Decoder", "sub": "ConvTranspose2d (No Skip)\n(256 -> 128 -> 64 -> 32 -> 16)"},
            {"id": "b_out", "x": 785, "y": 108, "w": 135, "h": 62, "fill": "#111111", "title": "Logit Output", "sub": "1 x 384 x 384"},
            {"id": "lbl2", "type": "text", "x": 50, "y": 242, "w": 240, "h": 30, "title": "UNet_Scratch (7.76M)"},
            {"id": "u_in", "x": 50, "y": 318, "w": 145, "h": 62, "fill": "#f4f4f5", "title": "RGB Input", "sub": "3 x 384 x 384"},
            {"id": "u_enc", "x": 235, "y": 308, "w": 200, "h": 82, "title": "4-Level Encoder", "sub": "Double ConvBlock\n(32 -> 64 -> 128 -> 256)"},
            {"id": "u_bot", "x": 385, "y": 420, "w": 190, "h": 60, "fill": "#f4f4f5", "title": "Bottleneck", "sub": "512 Channels (24 x 24)"},
            {"id": "u_dec", "x": 525, "y": 308, "w": 200, "h": 82, "title": "4-Level Decoder", "sub": "UpConv + Concat\n(256 -> 128 -> 64 -> 32)"},
            {"id": "u_out", "x": 785, "y": 318, "w": 135, "h": 62, "fill": "#111111", "title": "Logit Output", "sub": "1 x 384 x 384"},
        ],
        "edges": [
            {"src": "b_in", "dst": "b_enc", "route": "right"},
            {"src": "b_enc", "dst": "b_dec", "route": "right"},
            {"src": "b_dec", "dst": "b_out", "route": "right"},
            {"src": "u_in", "dst": "u_enc", "route": "right"},
            {"src": "u_enc", "dst": "u_bot", "route": "pts", "pts": [(335, 390), (335, 450), (385, 450)]},
            {"src": "u_bot", "dst": "u_dec", "route": "pts", "pts": [(575, 450), (625, 450), (625, 390)]},
            {"src": "u_enc", "dst": "u_dec", "route": "skip_top", "dashed": True, "label": "Skip Connections", "label_xy": (480, 274)},
            {"src": "u_dec", "dst": "u_out", "route": "right"},
        ],
    },
    {
        "id": "tab3",
        "name": "UNet ResNet34 and DeepLabV3+",
        "file": "03_unet_resnet34_deeplabv3p.png",
        "header": "Transfer Learning RGB Architectures (NB 02 & NB 03)",
        "w": 960,
        "h": 470,
        "nodes": [
            {"id": "lbl_r", "type": "text", "x": 45, "y": 50, "w": 260, "h": 30, "title": "U-Net ResNet-34 (24.44M) — NB 02"},
            {"id": "r_in", "x": 45, "y": 100, "w": 135, "h": 62, "fill": "#f4f4f5", "title": "RGB Input", "sub": "3 x 384 x 384"},
            {"id": "r_enc", "x": 220, "y": 90, "w": 225, "h": 82, "title": "ResNet-34 Encoder", "sub": "ImageNet Pretrained\nFrozen vs. Fine-Tuning"},
            {"id": "r_dec", "x": 540, "y": 90, "w": 200, "h": 82, "title": "U-Net Decoder", "sub": "Multi-Scale Feature Fusion"},
            {"id": "r_out", "x": 780, "y": 100, "w": 135, "h": 62, "fill": "#111111", "title": "Predicted Mask", "sub": "1 x 384 x 384"},
            {"id": "lbl_d", "type": "text", "x": 45, "y": 218, "w": 310, "h": 30, "title": "DeepLabV3+ EfficientNet-B2 (8.64M) — NB 03"},
            {"id": "d_in", "x": 45, "y": 308, "w": 135, "h": 62, "fill": "#f4f4f5", "title": "RGB Input", "sub": "3 x 384 x 384"},
            {"id": "d_enc", "x": 220, "y": 298, "w": 225, "h": 82, "title": "EfficientNet-B2 Encoder", "sub": "MBConv Backbone\n(8.64M Parameters)"},
            {"id": "d_aspp", "x": 530, "y": 262, "w": 210, "h": 64, "fill": "#f4f4f5", "title": "ASPP Module", "sub": "Multi-Scale Atrous Convolutions"},
            {"id": "d_dec", "x": 530, "y": 362, "w": 210, "h": 64, "title": "DeepLabV3+ Decoder", "sub": "Fuse Shallow & ASPP Features"},
            {"id": "d_out", "x": 780, "y": 308, "w": 135, "h": 62, "fill": "#111111", "title": "Predicted Mask", "sub": "1 x 384 x 384"},
        ],
        "edges": [
            {"src": "r_in", "dst": "r_enc", "route": "right"},
            {"src": "r_enc", "dst": "r_dec", "route": "right", "dashed": True, "label": "Skip Features", "label_xy": (492, 118)},
            {"src": "r_dec", "dst": "r_out", "route": "right"},
            {"src": "d_in", "dst": "d_enc", "route": "right"},
            {"src": "d_enc", "dst": "d_aspp", "route": "pts", "pts": [(445, 320), (485, 320), (485, 294), (530, 294)], "label": "Deep", "label_xy": (488, 282)},
            {"src": "d_enc", "dst": "d_dec", "route": "pts", "pts": [(445, 356), (485, 356), (485, 394), (530, 394)], "dashed": True, "label": "Shallow", "label_xy": (488, 408)},
            {"src": "d_aspp", "dst": "d_dec", "route": "down"},
            {"src": "d_dec", "dst": "d_out", "route": "pts", "pts": [(740, 394), (760, 394), (760, 339), (780, 339)]},
        ],
    },
    {
        "id": "tab4",
        "name": "Multimodal 4-Channel RGB TDisp_G",
        "file": "04_multimodal_4ch_rgb_tdispg.png",
        "header": "Multimodal 4-Channel Architecture: RGB + TDisp_G (NB 04)",
        "w": 1060,
        "h": 310,
        "nodes": [
            {"id": "m_rgb", "x": 40, "y": 82, "w": 225, "h": 66, "fill": "#f4f4f5", "title": "RGB Image (3 Channels)", "sub": "ImageNet Normalization"},
            {"id": "m_td", "x": 40, "y": 186, "w": 225, "h": 66, "fill": "#f4f4f5", "title": "TDisp_G Disparity (1 Ch)", "sub": "Local Stats (0.2657 / 0.2998)"},
            {"id": "m_cat", "x": 320, "y": 132, "w": 180, "h": 72, "title": "Channel Concat", "sub": "Tensor: 4 x 384 x 384"},
            {"id": "m_conv1", "x": 550, "y": 122, "w": 250, "h": 92, "title": "Modified ResNet-34 conv1", "sub": "Ch 1-3: Copy ImageNet Weights\nCh 4: Mean of RGB Kernel Weights"},
            {"id": "m_unet", "x": 845, "y": 132, "w": 180, "h": 72, "fill": "#111111", "title": "U-Net Decoder & Head", "sub": "Focal-Dice Loss + Cosine LR"},
        ],
        "edges": [
            {"src": "m_rgb", "dst": "m_cat", "route": "pts", "pts": [(265, 115), (292, 115), (292, 155), (320, 155)]},
            {"src": "m_td", "dst": "m_cat", "route": "pts", "pts": [(265, 219), (292, 219), (292, 181), (320, 181)]},
            {"src": "m_cat", "dst": "m_conv1", "route": "right"},
            {"src": "m_conv1", "dst": "m_unet", "route": "right"},
        ],
    },
    {
        "id": "tab5",
        "name": "Soft-Voting Ensemble Top-3",
        "file": "05_soft_voting_ensemble_top3.png",
        "header": "Weighted Soft-Voting Ensemble — Top-3 Models (NB 05)",
        "w": 980,
        "h": 380,
        "nodes": [
            {"id": "s_m2", "x": 50, "y": 72, "w": 235, "h": 64, "fill": "#f4f4f5", "title": "U-Net ResNet-34 FT", "sub": "Probability Map P1 (IoU 0.7183)"},
            {"id": "s_m3", "x": 50, "y": 168, "w": 235, "h": 64, "fill": "#f4f4f5", "title": "DeepLabV3+ EffNet-B2", "sub": "Probability Map P2 (IoU 0.7289)"},
            {"id": "s_m4", "x": 50, "y": 264, "w": 235, "h": 64, "fill": "#f4f4f5", "title": "U-Net ResNet-34 4-Ch", "sub": "Probability Map P3 (IoU 0.7953)"},
            {"id": "s_agg", "x": 400, "y": 162, "w": 285, "h": 76, "title": "Weighted Aggregation (Soft-Voting)", "sub": "P_ens = 0.25 P1 + 0.25 P2 + 0.50 P3"},
            {"id": "s_thr", "x": 740, "y": 166, "w": 195, "h": 68, "fill": "#111111", "title": "Threshold 0.50", "sub": "Final Mask (IoU 0.7972)"},
        ],
        "edges": [
            {"src": "s_m2", "dst": "s_agg", "route": "pts", "pts": [(285, 104), (368, 104), (368, 174), (400, 174)], "label": "w1 = 0.25", "label_xy": (325, 92)},
            {"src": "s_m3", "dst": "s_agg", "route": "right", "label": "w2 = 0.25", "label_xy": (325, 188)},
            {"src": "s_m4", "dst": "s_agg", "route": "pts", "pts": [(285, 296), (368, 296), (368, 226), (400, 226)], "label": "w3 = 0.50", "label_xy": (325, 310)},
            {"src": "s_agg", "dst": "s_thr", "route": "right"},
        ],
    },
    {
        "id": "tab6",
        "name": "Dataset Directory Structure",
        "file": "06_dataset_directory_structure.png",
        "header": "Pothole-600 Official Dataset Directory Structure",
        "w": 760,
        "h": 310,
        "nodes": [
            {"id": "d_root", "x": 240, "y": 54, "w": 280, "h": 58, "fill": "#111111", "title": "pothole600/", "sub": "600 Triplets  |  1,800 .png Files"},
            {"id": "d_tr", "x": 50, "y": 152, "w": 185, "h": 50, "fill": "#f4f4f5", "title": "training/", "sub": "240 Triplets (40%)"},
            {"id": "d_va", "x": 287, "y": 152, "w": 185, "h": 50, "fill": "#f4f4f5", "title": "validation/", "sub": "180 Triplets (30%)"},
            {"id": "d_te", "x": 524, "y": 152, "w": 185, "h": 50, "fill": "#f4f4f5", "title": "testing/", "sub": "180 Triplets (30%)"},
            {"id": "tr_r", "x": 38, "y": 236, "w": 64, "h": 44, "title": "rgb/", "sub": "240", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "tr_t", "x": 110, "y": 236, "w": 64, "h": 44, "title": "tdisp/", "sub": "240", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "tr_l", "x": 182, "y": 236, "w": 64, "h": 44, "title": "label/", "sub": "240", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "va_r", "x": 275, "y": 236, "w": 64, "h": 44, "title": "rgb/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "va_t", "x": 347, "y": 236, "w": 64, "h": 44, "title": "tdisp/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "va_l", "x": 419, "y": 236, "w": 64, "h": 44, "title": "label/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "te_r", "x": 512, "y": 236, "w": 64, "h": 44, "title": "rgb/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "te_t", "x": 584, "y": 236, "w": 64, "h": 44, "title": "tdisp/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
            {"id": "te_l", "x": 656, "y": 236, "w": 64, "h": 44, "title": "label/", "sub": "180", "title_fs": 8.6, "sub_fs": 8.0},
        ],
        "edges": [
            {"src": "d_root", "dst": "d_tr", "route": "down", "my": 130},
            {"src": "d_root", "dst": "d_va", "route": "down", "my": 130},
            {"src": "d_root", "dst": "d_te", "route": "down", "my": 130},
            {"src": "d_tr", "dst": "tr_r", "route": "down", "my": 218},
            {"src": "d_tr", "dst": "tr_t", "route": "down", "my": 218},
            {"src": "d_tr", "dst": "tr_l", "route": "down", "my": 218},
            {"src": "d_va", "dst": "va_r", "route": "down", "my": 218},
            {"src": "d_va", "dst": "va_t", "route": "down", "my": 218},
            {"src": "d_va", "dst": "va_l", "route": "down", "my": 218},
            {"src": "d_te", "dst": "te_r", "route": "down", "my": 218},
            {"src": "d_te", "dst": "te_t", "route": "down", "my": 218},
            {"src": "d_te", "dst": "te_l", "route": "down", "my": 218},
        ],
    },
]


def main() -> None:
    OUT_PNG_DIR.mkdir(parents=True, exist_ok=True)
    tree = build_drawio_xml(SHEETS)
    ET.indent(tree, space="  ")
    tree.write(OUT_DRAWIO, encoding="utf-8", xml_declaration=True)
    print(f"Saved English draw.io: {OUT_DRAWIO} ({OUT_DRAWIO.stat().st_size / 1024:.1f} KB)")

    for sheet in SHEETS:
        out_png = OUT_PNG_DIR / sheet["file"]
        render_sheet_png(sheet, out_png)
        print(f"Rendered {out_png.name}: {out_png.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
