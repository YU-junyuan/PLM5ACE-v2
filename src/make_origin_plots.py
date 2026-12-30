# -*- coding: utf-8 -*-
"""Drive the visible local Origin 2024 GUI via originpro (ApplicationSI) to plot PLM5ACE-v2 results.

Notes:
- Runs inside the user's visible OriginPro window so the 4 graphs and 4 workbooks remain open for inspection/editing.
- This installation is the Chinese build of Origin 2024, which has a documented rendering bug that draws an
  overline bar above rich-text labels (OriginLab forum TOPIC_ID=48367); switching UI language is disabled by license.
- To deliver clean publication PNGs, we temporarily hide xb/yl/legend when exporting the Origin graph elements,
  then draw crisp Arial axis titles and legends with Pillow at the exact recorded positions. Titles/legends are
  restored in the live GUI and inside the saved .opju project.
"""
import csv
import json
import os
import time

import originpro as op
import originpro.config as cfg
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUTDIR = os.path.join(RESULTS, "origin_plots")
os.makedirs(OUTDIR, exist_ok=True)
OPJU_PATH = os.path.join(OUTDIR, "PLM5ACE_Origin2024_Plots.opju")
RAWDIR = os.path.join(OUTDIR, "_raw")
os.makedirs(RAWDIR, exist_ok=True)

ARIAL = r"C:\Windows\Fonts\arial.ttf"
ARIAL_B = r"C:\Windows\Fonts\arialbd.ttf"

SHORT_MAP = {
    "BP_MLP": "BP-MLP", "ga": "GA-BP", "random": "Rand-BP",
    "MLP_sklearn": "MLP-sk", "LR": "LR", "SVM_RBF": "SVM",
    "GradientBoosting": "GBDT", "ExtraTrees": "ExtraT",
    "RandomForest": "RF", "AdaBoost": "AdaB", "KNN": "KNN",
    "GaussianNB": "GNB", "DecisionTree": "DT", "CNN_Attn": "CNN-Att",
    "BiLSTM_Attn": "BiLSTM", "ESM2_Finetune": "ESM2-FT",
}


def read_main(protocol):
    path = os.path.join(RESULTS, f"main_comparison_protocol_{protocol}.csv")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["short"] = SHORT_MAP.get(r["model_key"], r["model_key"])
        for k in ["AUC", "MCC", "BACC"]:
            r[k] = float(r[k])
    rows.sort(key=lambda r: r["AUC"], reverse=True)
    return rows


def read_hist(filename):
    with open(os.path.join(RESULTS, filename), encoding="utf-8") as f:
        return json.load(f)


def lt_num_list(vals):
    return "{" + ",".join(f"{float(v):.8g}" for v in vals) + "}"


def make_numeric_sheet(title, cols):
    wks = op.new_book("w", lname=title)[0]
    wks.obj.Cols = len(cols)
    for i, (name, axis, data) in enumerate(cols):
        wks.obj[i].SetLongName(name)
        wks.obj.SetColDesignations(axis, 0, i, i)
        if axis != "L":
            wks.lt_exec(f"col({i+1}) = {lt_num_list(data)};")
    # Verify all rows were written (Column.SetData default start truncates otherwise)
    got = len(wks.to_list(0))
    exp = len(cols[0][2])
    assert got == exp, f"Row mismatch on {title}: got {got}, expected {exp}"
    return wks


def rect_px(obj, sx, sy):
    left = obj.GetNumProp("left") * sx
    top = obj.GetNumProp("top") * sy
    w = obj.GetNumProp("width") * sx
    h = obj.GetNumProp("height") * sy
    return left, top, w, h


def set_label_pos(lbl, x, y, rotate=0, fsize=16):
    lbl.obj.SetNumProp("font", F_ARIAL_IDX)
    lbl.obj.SetNumProp("fsize", fsize)
    lbl.obj.SetNumProp("box", 0)
    lbl.obj.SetNumProp("rotate", rotate)
    lbl.obj.SetNumProp("x", x)
    lbl.obj.SetNumProp("y", y)


def draw_centered(draw, cx, cy, text, font):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, fill=(0, 0, 0), font=font)


def draw_rotated_label(base_img, cx, cy, text, font):
    bbox = font.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 20
    tmp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (255, 255, 255, 0))
    d = ImageDraw.Draw(tmp)
    d.text((pad - bbox[0], pad - bbox[1]), text, fill=(0, 0, 0, 255), font=font)
    rot = tmp.rotate(90, expand=True, resample=Image.BICUBIC)
    base_img.paste(rot, (int(cx - rot.width / 2), int(cy - rot.height / 2)), rot)


def draw_legend(draw, x0, y0, items, font, row_h=48, box_w=56):
    """items: list of (label, color_rgb, style) where style in ('bar','solid','dash')."""
    max_tw = 0
    for text, _, _ in items:
        b = draw.textbbox((0, 0), text, font=font)
        max_tw = max(max_tw, b[2] - b[0])
    total_w = box_w + 20 + max_tw + 30
    total_h = len(items) * row_h + 24
    draw.rectangle([x0, y0, x0 + total_w, y0 + total_h], fill=(255, 255, 255))
    y = y0 + 12
    for text, color, style in items:
        cy = y + row_h * 0.45
        if style == "bar":
            draw.rectangle([x0 + 8, y + 2, x0 + box_w, y + row_h - 10], fill=color, outline=(0, 0, 0), width=1)
        elif style == "solid":
            draw.line([(x0 + 8, cy), (x0 + box_w, cy)], fill=color, width=6)
        elif style == "dash":
            seg = 12
            xx = x0 + 8
            while xx < x0 + box_w - 2:
                draw.line([(xx, cy), (min(xx + seg, x0 + box_w), cy)], fill=color, width=5)
                xx += seg + 9
        draw.text((x0 + box_w + 20, y + 2), text, fill=(0, 0, 0), font=font)
        y += row_h


def export_clean(gp, gl, filename, xtitle, ytitle, legend_items, x_lbl_pos, y_lbl_pos, legend_anchor=None):
    """Export graph elements without rich-text titles/legend, then draw clean text with PIL."""
    xb = gl.label("xb")
    yl = gl.label("yl")
    leg = gl.label("legend")
    # Make sure all three exist so positions are computed
    if xb is None:
        xb = gl.add_label(xtitle, 5, -1)
    if yl is None:
        yl = gl.add_label(ytitle, -1, 0.5)

    page_w = gp.obj.GetNumProp("width")
    page_h = gp.obj.GetNumProp("height")

    # Hide titles and legend for clean base render
    for lb in (xb, yl, leg):
        if lb is not None:
            lb.obj.SetNumProp("show", 0)
    gl.lt_exec("doc -r;")
    time.sleep(0.3)

    raw_path = os.path.join(RAWDIR, filename)
    gp.save_fig(raw_path, type="png", replace=True, width=2000)

    # Restore labels in live GUI immediately
    for lb in (xb, yl, leg):
        if lb is not None:
            lb.obj.SetNumProp("show", 1)

    img = Image.open(raw_path).convert("RGB")
    W, H = img.size
    sx, sy = W / page_w, H / page_h
    draw = ImageDraw.Draw(img)

    # Use the native xb position (data coords recorded in x_lbl_pos via rect) for alignment
    # Better: compute xb center from data x coordinate via layer frame
    # x_lbl_pos = (cx_px, cy_px) computed by caller from axis mapping
    font_title = ImageFont.truetype(ARIAL, 46)
    font_leg = ImageFont.truetype(ARIAL, 36)

    cx, cy = x_lbl_pos(W, H)
    draw_centered(draw, cx, cy, xtitle, font_title)

    yx, yy = y_lbl_pos(W, H)
    draw_rotated_label(img, yx, yy, ytitle, font_title)

    if legend_anchor is not None:
        lx, ly = legend_anchor(W, H)
        draw_legend(draw, lx, ly, legend_items, font_leg)

    out_path = os.path.join(OUTDIR, filename)
    img.save(out_path, dpi=(300, 300))
    print("Saved clean PNG:", out_path, img.size)
    return img


def find_layer_frame_px(img):
    """Locate the main plot frame (left vertical axis line and bottom horizontal axis line)."""
    import numpy as np
    arr = np.asarray(img.convert("L"))
    H, W = arr.shape
    dark = arr < 100
    col_counts = dark.sum(axis=0)
    xs = np.arange(W)
    x_mask = (xs >= int(W * 0.12)) & (xs <= int(W * 0.22))
    best_x = int(xs[x_mask][np.argmax(col_counts[x_mask])])
    row_counts = dark[:, best_x:].sum(axis=1)
    ys = np.arange(H)
    y_mask = (ys >= int(H * 0.55)) & (ys <= int(H * 0.95))
    best_y = int(ys[y_mask][np.argmax(row_counts[y_mask])])
    # Find axis line extents at best_x / best_y
    dark_ys = np.where(dark[:, best_x])[0]
    top_y = int(dark_ys.min())
    axis_run = best_y - top_y
    dark_xs = np.where(dark[best_y])[0]
    dark_xs = dark_xs[dark_xs >= best_x]
    right_x = int(dark_xs.max())
    return best_x, best_y, right_x, axis_run


F_ARIAL_IDX = 0


def style_bar(gl, labels, ylim, rotate=45):
    n = len(labels)
    tick_pos = " ".join(str(i) for i in range(1, n + 1))
    label_str = " ".join(labels)
    cmd = f"""
    range ll = !;
    ll.x.rescale = 1;
    ll.x.from = 0.5;
    ll.x.to = {n + 0.5};
    ll.y.rescale = 1;
    ll.y.from = {ylim[0]};
    ll.y.to = {ylim[1]};
    ll.y.inc = {ylim[2]};
    ll.x.label.rotate = {rotate};
    ll.x.label.type = 10;
    ll.x.label.string$ = "{label_str}";
    ll.x.ticksbydata$ = "{tick_pos}";
    ll.y.decPlaces = 2;
    ll.x.label.font = font(Arial);
    ll.y.label.font = font(Arial);
    ll.x.thickness = 2;
    ll.y.thickness = 2;
    ll.x.label.fsize = 13;
    ll.y.label.fsize = 16;
    legend.border = 0;
    """
    gl.lt_exec(cmd)
    # Keep native axis titles present (for OPJU/GUI), positioned well
    gl.lt_exec('label -xb Model;')
    # Position xb lower so it clears 45-degree tick labels
    xb = gl.label("xb")
    if xb is not None:
        span = ylim[1] - ylim[0]
        xb.obj.SetNumProp("font", F_ARIAL_IDX)
        xb.obj.SetNumProp("fsize", 16)
        xb.obj.SetNumProp("rotate", 0)
        xb.obj.SetNumProp("x", (0.5 + n + 0.5) / 2)
        xb.obj.SetNumProp("y", ylim[0] - span * 0.30)
        xb.obj.SetNumProp("box", 0)
    yl = gl.label("yl")
    if yl is not None:
        yl.obj.SetNumProp("font", F_ARIAL_IDX)
        yl.obj.SetNumProp("fsize", 16)
        yl.obj.SetNumProp("box", 0)
    if gl.label("legend") is not None:
        gl.label("legend").obj.SetNumProp("fsize", 13)
        gl.label("legend").obj.SetNumProp("font", F_ARIAL_IDX)


def make_bar_pair(title, graph_lname, png_name, labels, y1_list, y1_lname, y2_list, y2_lname, ylim, ytitle, leg_colors, leg_styles):
    n = len(labels)
    wks = make_numeric_sheet(title, [
        ("X1", "X", [i - 0.2 for i in range(1, n + 1)]),
        (y1_lname, "Y", y1_list),
        ("X2", "X", [i + 0.2 for i in range(1, n + 1)]),
        (y2_lname, "Y", y2_list),
    ])
    gp = op.new_graph(lname=graph_lname)
    gl = gp[0]
    p1 = gl.add_plot(wks, coly=1, colx=0, type="c")
    p1.color = leg_colors[0]
    p2 = gl.add_plot(wks, coly=3, colx=2, type="c")
    p2.color = leg_colors[1]
    gl.lt_exec("range r1 = !1; set r1 -vg 80; range r2 = !2; set r2 -vg 80;")
    style_bar(gl, labels, ylim, rotate=45)
    yl = gl.label("yl")
    if yl is not None:
        yl.text = ytitle
        yl.obj.SetNumProp("x", 0.5 - (2.2 if n >= 16 else 1.6))
        yl.obj.SetNumProp("y", (ylim[0] + ylim[1]) / 2)

    def x_pos(W, H):
        img_tmp = Image.open(os.path.join(RAWDIR, png_name))
        # frame from already exported image passed via closure isn't available yet; compute linearly from layer
        left = gl.obj.GetNumProp("x.from")
        right = gl.obj.GetNumProp("x.to")
        # Use layer frame position via layer object numeric props
        lx = gl.obj.GetNumProp("left")
        lw = gl.obj.GetNumProp("width")
        pgw = gp.obj.GetNumProp("width")
        # fallback using pixel detection below in export_clean wrapper
        return 0, 0

    # Export clean base, then compute positions from frame detection (precise to pixel)
    for lbname in ("xb", "yl", "legend"):
        lb = gl.label(lbname)
        if lb is not None:
            lb.obj.SetNumProp("show", 0)
    gl.lt_exec("doc -r;")
    time.sleep(0.3)
    raw_path = os.path.join(RAWDIR, png_name)
    gp.save_fig(raw_path, type="png", replace=True, width=2000)
    for lbname in ("xb", "yl", "legend"):
        lb = gl.label(lbname)
        if lb is not None:
            lb.obj.SetNumProp("show", 1)

    img = Image.open(raw_path).convert("RGB")
    left_x, bottom_y, right_x, axis_run = find_layer_frame_px(img)
    W, H = img.size
    draw = ImageDraw.Draw(img)
    font_title = ImageFont.truetype(ARIAL, 46)
    font_leg = ImageFont.truetype(ARIAL, 36)

    # X title below the 45-degree labels: labels end around bottom_y + 0.32*(axis length)
    cx = (left_x + right_x) / 2
    x_title_y = H - 75
    draw_centered(draw, cx, x_title_y, "Model", font_title)

    # Y title to the left of Y tick labels
    y_center = bottom_y - axis_run / 2
    y_title_x = max(40, left_x - 195)
    draw_rotated_label(img, y_title_x, y_center, ytitle, font_title)

    # Legend in upper right inside frame (above bars: y=1.05 limit leaves whitespace above 0.92 bars)
    leg_w_est = 330
    lx = right_x - leg_w_est - 30
    ly = (bottom_y - axis_run) + 45
    draw_legend(draw, lx, ly, list(zip([y1_lname, y2_lname], leg_colors, leg_styles)), font_leg)

    out_path = os.path.join(OUTDIR, png_name)
    img.save(out_path, dpi=(300, 300))
    print("Saved clean bar PNG:", out_path, img.size)
    return gp, gl


def main():
    global F_ARIAL_IDX
    cfg.po.Attach()  # Attach to visible GUI Origin instance
    cfg.po.LT_execute("__fidx = font(Arial);")
    F_ARIAL_IDX = int(cfg.po.LT_get_var("__fidx"))

    # Clean all pre-existing test windows in this fresh GUI session (it holds no user data)
    try:
        for pg in list(op.pages()):
            try:
                pg.lname  # touch
                cfg.po.LT_execute(f"win -c {pg.name};")
            except Exception:
                pass
    except Exception:
        pass
    for wname in ["Book1", "Book2", "Book3", "GuiTestGraph", "GuiTestData", "TmpPropCheck"]:
        try:
            cfg.po.LT_execute(f"if(exist({wname})>0) win -c {wname};")
        except Exception:
            pass

    rows_a = read_main("A")
    rows_b = read_main("B")

    blue = (43, 108, 176)
    orange = (237, 125, 49)

    gp1, gl1 = make_bar_pair(
        "Protocol A Results", "Origin_Fig1_ProtocolA", "Origin_Fig1_ProtocolA_AUC_MCC.png",
        [r["short"] for r in rows_a],
        [r["AUC"] for r in rows_a], "Test AUC",
        [r["MCC"] for r in rows_a], "MCC",
        (0, 1.05, 0.2), "Score", (blue, orange), ("bar", "bar"),
    )

    gp2, gl2 = make_bar_pair(
        "Protocol B Results", "Origin_Fig2_ProtocolB", "Origin_Fig2_ProtocolB_AUC_MCC.png",
        [r["short"] for r in rows_b],
        [r["AUC"] for r in rows_b], "Test AUC",
        [r["MCC"] for r in rows_b], "MCC",
        (0, 1.0, 0.2), "Score", (blue, orange), ("bar", "bar"),
    )

    focus = ["BP-MLP", "GA-BP", "Rand-BP", "MLP-sk", "SVM", "LR", "CNN-Att", "ESM2-FT"]
    map_a = {r["short"]: r for r in rows_a}
    map_b = {r["short"]: r for r in rows_b}
    gp3, gl3 = make_bar_pair(
        "Generalization A vs B", "Origin_Fig3_Generalization", "Origin_Fig3_Generalization_AUC.png",
        focus,
        [map_a[k]["AUC"] for k in focus], "Protocol A",
        [map_b[k]["AUC"] for k in focus], "Protocol B",
        (0.5, 1.0, 0.1), "Test AUC", (blue, orange), ("bar", "bar"),
    )

    ga_a = read_hist("ga_history_protocol_A_seed42.json")
    rand_a = read_hist("random_history_protocol_A_seed42.json")
    wks4 = make_numeric_sheet("Convergence Protocol A", [
        ("Generation", "X", [h["gen"] for h in ga_a]),
        ("GA-BP Best", "Y", [h["best_auc"] for h in ga_a]),
        ("Rand-BP Best", "Y", [h["best_auc"] for h in rand_a]),
        ("GA-BP Mean", "Y", [h["mean_auc"] for h in ga_a]),
        ("Rand-BP Mean", "Y", [h["mean_auc"] for h in rand_a]),
    ])
    gp4 = op.new_graph(lname="Origin_Fig4_Convergence")
    gl4 = gp4[0]
    colors4 = [(192, 0, 0), (31, 78, 121), (235, 110, 110), (110, 160, 205)]
    for i, col in enumerate([1, 2, 3, 4]):
        p = gl4.add_plot(wks4, coly=col, colx=0, type="l")
        p.color = colors4[i]
        if i >= 2:
            gl4.lt_exec(f"range rr = !{i+1}; set rr -d 2; set rr -w 1500;")
        else:
            gl4.lt_exec(f"range rr = !{i+1}; set rr -w 1800;")
    gl4.lt_exec("""
        range ll = !;
        ll.x.rescale = 1; ll.y.rescale = 1;
        ll.x.from = 0; ll.x.to = 25; ll.x.inc = 5;
        ll.y.from = 0.86; ll.y.to = 0.90; ll.y.inc = 0.01;
        ll.x.label.rotate = 0; ll.y.decPlaces = 2;
        ll.x.label.font = font(Arial); ll.y.label.font = font(Arial);
        ll.x.label.fsize = 14; ll.y.label.fsize = 16;
        legend.border = 0;
        label -xb Generation;
        label -yl "Inner CV AUC";
    """)
    xb4 = gl4.label("xb")
    if xb4 is not None:
        xb4.obj.SetNumProp("font", F_ARIAL_IDX)
        xb4.obj.SetNumProp("fsize", 16)
        xb4.obj.SetNumProp("x", 12.5)
        xb4.obj.SetNumProp("y", 0.8515)
    yl4 = gl4.label("yl")
    if yl4 is not None:
        yl4.obj.SetNumProp("font", F_ARIAL_IDX)
        yl4.obj.SetNumProp("fsize", 16)
    leg4 = gl4.label("legend")
    if leg4 is not None:
        leg4.obj.SetNumProp("font", F_ARIAL_IDX)
        leg4.obj.SetNumProp("fsize", 13)

    # Export clean convergence base
    for lb in (xb4, yl4, leg4):
        if lb is not None:
            lb.obj.SetNumProp("show", 0)
    gl4.lt_exec("doc -r;")
    time.sleep(0.3)
    fname4 = "Origin_Fig4_Convergence_ProtocolA.png"
    raw4 = os.path.join(RAWDIR, fname4)
    gp4.save_fig(raw4, type="png", replace=True, width=2000)
    for lb in (xb4, yl4, leg4):
        if lb is not None:
            lb.obj.SetNumProp("show", 1)

    img4 = Image.open(raw4).convert("RGB")
    left_x4, bottom_y4, right_x4, axis_run4 = find_layer_frame_px(img4)
    draw4 = ImageDraw.Draw(img4)
    font_title = ImageFont.truetype(ARIAL, 46)
    font_leg = ImageFont.truetype(ARIAL, 36)
    draw_centered(draw4, (left_x4 + right_x4) / 2, img4.height - 85, "Generation", font_title)
    draw_rotated_label(img4, max(40, left_x4 - 195), bottom_y4 - axis_run4 / 2, "Inner CV AUC", font_title)
    leg_items4 = [
        ("GA-BP Best", colors4[0], "solid"),
        ("Rand-BP Best", colors4[1], "solid"),
        ("GA-BP Mean", colors4[2], "dash"),
        ("Rand-BP Mean", colors4[3], "dash"),
    ]
    draw_legend(draw4, right_x4 - 380 - 30, (bottom_y4 - axis_run4) + 40, leg_items4, font_leg, row_h=52, box_w=64)
    out4 = os.path.join(OUTDIR, fname4)
    img4.save(out4, dpi=(300, 300))
    print("Saved clean line PNG:", out4, img4.size)

    # Arrange windows in Origin GUI: tile or activate the generalization graph, maximize its child window for visibility
    gp3.activate()
    time.sleep(0.5)
    # Avoid modal dialogs: use doc -s or layer arrange without win -max (which prompted a dialog earlier)
    if os.path.exists(OPJU_PATH):
        os.remove(OPJU_PATH)
    ok = op.save(OPJU_PATH)
    print("Saved OPJU:", ok, os.path.exists(OPJU_PATH), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
