# SawitVision: oil palm FFB ripeness demo for Hugging Face Spaces (Gradio SDK)
# New interface with day and night looks (Dec 18). The model, preprocessing, lasso and Grad-CAM logic are the
# same as the previous app.py; only the layout and the way results are shown changed.
import os
import numpy as np
import cv2
import tensorflow as tf
import gradio as gr
from PIL import Image, ImageOps

# ZeroGPU Spaces refuse to start unless one function is marked @spaces.GPU.
# SawitVision runs fine on CPU, so this marker is never called; the model runs on CPU as before.
try:
    import spaces
    @spaces.GPU
    def _zerogpu_marker():
        return None
except ImportError:  # running outside Hugging Face
    pass

MODEL_PATH  = os.environ.get("SAWIT_MODEL", "sawitvision_mobilenetv2.keras")  # upload this file next to app.py
USE_CLAHE   = True                  # the 94.6% model was trained with bilateral filter + CLAHE
IMG_SIZE    = (224, 224)
classes     = ["Belum Masak", "Masak", "Terlalu Masak"]   # same order as the training folders
names       = ["Unripe", "Ripe", "Overripe"]
NUM_CLASSES = len(classes)

CONF_FLOOR      = 0.60    # below this, say the model is unsure (it ALWAYS picks one of the 3 classes)
KEEP_ONLY_LASSO = False   # False: classify the whole box around the loop (closest to the training photos)
LASSO_COLOUR    = "#00FF00"

# CSS class for each grade in the result card (its colour is set per theme in CSS below)
GRADE_KEYS = ["unripe", "ripe", "overripe"]


# ----------------------------------------------------------------------------------------------
# Model logic (unchanged)
# ----------------------------------------------------------------------------------------------
def sawit_preprocess(rgb, use_clahe=None):
    # same function as CELL 4 of the training notebook
    use_clahe = USE_CLAHE if use_clahe is None else use_clahe
    img = cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
    if use_clahe:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        bgr = cv2.bilateralFilter(bgr, d=5, sigmaColor=25, sigmaSpace=25)
        l, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
        l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
        img = cv2.cvtColor(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    return img


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file '{MODEL_PATH}' is not in this Space. Upload sawitvision_mobilenetv2.keras "
        "(Files > Add file > Upload files) next to app.py.")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
assert model.output_shape[-1] == NUM_CLASSES, f"Model has {model.output_shape[-1]} outputs, expected {NUM_CLASSES}"

# Grad-CAM that works whatever the layers are called: run the layers in order
# and split at the nested MobileNetV2 so the gradient reaches its last feature map.
_layers = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
_base_i = next(i for i, l in enumerate(_layers)
               if isinstance(l, tf.keras.Model) and "mobilenet" in l.name.lower())


def gradcam(img224_uint8, class_index=None):
    x = tf.convert_to_tensor(img224_uint8[None].astype("float32"))
    try:
        with tf.GradientTape() as tape:
            h = x
            for l in _layers[:_base_i]:
                h = l(h, training=False)
            conv = _layers[_base_i](h, training=False)
            tape.watch(conv)
            y = conv
            for l in _layers[_base_i + 1:]:
                y = l(y, training=False)
            preds = y
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            score = preds[:, class_index]
        grads = tape.gradient(score, conv)
        cam = tf.nn.relu(tf.reduce_sum(conv[0] * tf.reduce_mean(grads, axis=(0, 1, 2)), axis=-1)).numpy()
        return cam / (cam.max() + 1e-8), preds[0].numpy()
    except Exception as e:                      # still answers, just without a heat map
        print("Grad-CAM skipped:", e)
        return np.zeros((7, 7)), model.predict(x, verbose=0)[0]


def overlay(img224_uint8, cam, alpha=0.45):
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, IMG_SIZE)), cv2.COLORMAP_JET)
    return cv2.addWeighted(img224_uint8, 1 - alpha, cv2.cvtColor(heat, cv2.COLOR_BGR2RGB), alpha, 0)


# Start-up check in the Space's Logs: three different colours should not all get the same scores.
_probe = [np.full((300, 300, 3), c, np.uint8) for c in [(40, 40, 40), (220, 90, 30), (120, 20, 15)]]
_outs = np.array([model.predict(sawit_preprocess(p)[None].astype("float32"), verbose=0)[0] for p in _probe])
print("Loaded:", MODEL_PATH, "| TensorFlow", tf.__version__, "| Gradio", gr.__version__)
for row in _outs:
    print("   ", "  ".join(f"{n} {v:.0%}" for n, v in zip(names, row)))
if np.abs(_outs - _outs.mean(0)).max() < 0.02:
    print("WARNING: every input gets the same answer. This looks like the wrong model file.")


def _rgb(arr):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return arr[..., :3].astype("uint8")


def _stroke_mask(editor_value, shape):
    # Pixels painted with the brush, as a 0/255 mask the size of the original photo
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for layer in (editor_value or {}).get("layers") or []:
        layer = np.asarray(layer)
        if layer.ndim == 3 and layer.shape[-1] == 4:
            m = (layer[..., 3] > 0).astype(np.uint8) * 255
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask |= m
    return mask


def _lasso_region(stroke):
    # Turn the drawn loop into a filled region. An unclosed loop falls back to its outer (convex) shape.
    contours, _ = cv2.findContours(stroke, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    filled = np.zeros_like(stroke)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    hull = cv2.convexHull(np.vstack(contours))
    hull_mask = np.zeros_like(stroke)
    cv2.fillPoly(hull_mask, [hull], 255)
    if filled.sum() < 0.5 * hull_mask.sum():      # loop wasn't closed: join the ends
        filled = hull_mask
    return filled



# ----------------------------------------------------------------------------------------------
# Result card (HTML)
# ----------------------------------------------------------------------------------------------
def _pct(v):
    return "<0.1%" if v < 0.001 else f"{v * 100:.1f}%"


def _ring(value, key=None):
    r = 52
    circ = 2 * np.pi * r
    if value is None:
        arc, big = "", "&ndash;"
    else:
        dash = max(0.0, min(1.0, float(value))) * circ
        arc = (f'<circle cx="60" cy="60" r="{r}" fill="none" style="stroke:var(--sv-{key})" stroke-width="9" '
               f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {circ:.1f}" transform="rotate(-90 60 60)"/>')
        big = _pct(value)
    return (f'<svg class="sv-ring" viewBox="0 0 120 120" aria-hidden="true">'
            f'<circle cx="60" cy="60" r="{r}" fill="none" style="stroke:var(--sv-ring-track)" stroke-width="9"/>{arc}'
            f'<text x="60" y="62" text-anchor="middle" class="sv-ring-big" style="fill:var(--sv-strong)">{big}</text>'
            f'<text x="60" y="80" text-anchor="middle" class="sv-ring-small" style="fill:var(--sv-muted)">confidence</text></svg>')


def _bars(p=None):
    top = int(np.argmax(p)) if p is not None else -1
    rows = []
    for i, (en, ms) in enumerate(zip(names, classes)):
        v = float(p[i]) if p is not None else 0.0
        key = GRADE_KEYS[i]
        is_top = i == top
        tick = " &#10003;" if is_top else ""
        rows.append(
            f'<div class="sv-grade{" sv-top" if is_top else ""}">'
            f'<div class="sv-grade-name"><b class="{"sv-c-" + key if is_top else ""}">{en}{tick}</b>'
            f'<span>{ms.capitalize()}</span></div>'
            f'<div class="sv-bar"><div class="{"sv-bg-" + key if is_top else "sv-bg-other"}" '
            f'style="width:{v * 100:.1f}%"></div></div>'
            f'<div class="sv-grade-pct">{_pct(v) if p is not None else "&ndash;"}</div></div>')
    return "".join(rows)


def render_result(p=None, note=None, error=None):
    if p is None:
        badge = '<span class="sv-badge sv-wait">Waiting</span>'
        msg = error or "Draw a loop around one bunch, then press Check ripeness."
        head = (f'<div class="sv-result-main"><div><div class="sv-class sv-empty">No result yet</div>'
                f'<div class="sv-msg{" sv-err" if error else ""}">{msg}</div></div>{_ring(None)}</div>')
    else:
        top = int(np.argmax(p))
        key = GRADE_KEYS[top]
        unsure = p[top] < CONF_FLOOR
        badge = ('<span class="sv-badge sv-warn">Low confidence</span>' if unsure
                 else '<span class="sv-badge">Analysed</span>')
        head = (f'<div class="sv-result-main"><div><div class="sv-class sv-c-{key}">{names[top]}</div>'
                f'<div class="sv-malay">{classes[top].capitalize()}</div>'
                f'{f"<div class=sv-msg>{note}</div>" if note else ""}</div>{_ring(p[top], key)}</div>')
    return (f'<div class="sv-result"><div class="sv-card-head"><span>Ripeness result</span>{badge}</div>'
            f'{head}<div class="sv-divider"></div><div class="sv-caps">Confidence by grade</div>'
            f'{_bars(p)}</div>')


# ----------------------------------------------------------------------------------------------
# Event handlers
# ----------------------------------------------------------------------------------------------
def _editor_value(img):
    return {"background": img, "layers": [], "composite": img}


def _reset_outputs():
    # result card, 3 analysis images, stored crop, and the empty "How the model decided" parts
    return (render_result(), None, None, None, None, *trace_empty())


def load_upload(path):
    if not path:
        return (gr.skip(),) * (2 + N_RESET)
    img = _rgb(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    return (_editor_value(img), img, *_reset_outputs())


def load_camera(photo):
    if photo is None:
        return (gr.skip(),) * (3 + N_RESET)
    img = _rgb(photo)
    return (_editor_value(img), img, *_reset_outputs(), gr.Image(visible=False))


def show_camera():
    return gr.Image(value=None, visible=True)


def clear_loop(original):
    if original is None:
        return gr.skip()
    return _editor_value(original)


def remove_photo():
    return (None, None, *_reset_outputs(), gr.Image(value=None, visible=False))


def classify_lasso(editor_value, original):
    def fail(text):
        return render_result(error=text), None, None, None, None, *trace_empty()

    if original is None:
        return fail("Upload or take a photo first.")
    stroke = _stroke_mask(editor_value, original.shape)
    region = _lasso_region(stroke) if stroke.any() else None
    if region is None:
        return fail("Draw a loop around one bunch first.")
    x, y, w, h = cv2.boundingRect(region)
    if min(w, h) < 32:
        return fail("The loop is too small. Draw a bigger loop.")

    crop = original[y:y + h, x:x + w].copy()
    if KEEP_ONLY_LASSO:
        inside = region[y:y + h, x:x + w] > 0
        crop[~inside] = crop[inside].mean(axis=0).astype("uint8")

    before = cv2.resize(crop, IMG_SIZE, interpolation=cv2.INTER_AREA)
    after = sawit_preprocess(crop)
    cam, p = gradcam(after)
    top = int(p.argmax())
    print(f"Selected region {w}x{h} px: {names[top]} {p[top]:.1%}")
    note = None
    if p[top] < CONF_FLOOR:
        note = "Low confidence. Draw a tighter loop around the fruitlets or retake in better light."
    return render_result(p, note=note), before, after, overlay(after, cam), after, *trace_empty()


# ----------------------------------------------------------------------------------------------
# "How the model decided": trace one crop back through the network (runs only when asked)
#   1. what each depth of MobileNetV2 reacts to (feature maps)
#   2. Grad-CAM for each of the 3 grades
#   3. occlusion test: hide one part at a time and see how much the score drops
#   4. the last step in numbers: which of the 1280 features added most to the chosen grade
# ----------------------------------------------------------------------------------------------
STAGES = [  # (layer inside MobileNetV2, depth, what it usually reacts to)
    ("Conv1_relu",           "Early",        "edges and colour changes"),
    ("block_3_expand_relu",  "Early-middle", "small textures, fruitlet borders"),
    ("block_6_expand_relu",  "Middle",       "fruitlet-sized textures and shapes"),
    ("block_13_expand_relu", "Deep",         "larger parts of the bunch"),
    ("out_relu",             "Last",         "1280 high-level features (Grad-CAM reads this layer)"),
]
OCC_PATCH, OCC_STRIDE = 56, 28          # 7 x 7 = 49 covered versions of the crop, one batch on CPU

_base_net   = _layers[_base_i]
_pre_layers = _layers[:_base_i]
_head       = _layers[_base_i + 1:]
try:
    _have = {l.name for l in _base_net.layers}
    _stages = [s for s in STAGES if s[0] in _have]
    _feat_model = tf.keras.Model(_base_net.inputs, [_base_net.get_layer(s[0]).output for s in _stages])
except Exception as e:
    print("Feature maps unavailable:", e)
    _stages, _feat_model = [], None
_dense = [l for l in _head if isinstance(l, tf.keras.layers.Dense)]
# The "last step in numbers" part needs the plain head from training: GAP -> (Dropout) -> Dense(3)
_simple_head = (len(_dense) == 1 and len(_head) > 0
                and isinstance(_head[0], tf.keras.layers.GlobalAveragePooling2D)
                and all(isinstance(l, (tf.keras.layers.GlobalAveragePooling2D, tf.keras.layers.Dropout,
                                       tf.keras.layers.Dense)) for l in _head))

N_TRACE = 5   # trace_html, stage gallery, per-grade gallery, occlusion gallery, feature gallery
N_RESET = 4 + 1 + N_TRACE


def trace_empty(text="Check a crop first, then press Trace this crop."):
    return (f'<div class="sv-sub">{text}</div>', None, None, None, None)


def _norm(m):
    m = np.asarray(m, "float32")
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo + 1e-8)


def _tile(m, size=112):
    # one activation map -> colour tile; NEAREST keeps the real grid size visible (7x7 stays blocky)
    m = cv2.resize(_norm(m), (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * m), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def _strip(tiles, gap=6):
    out = [tiles[0]]
    for t in tiles[1:]:
        out += [np.full((t.shape[0], gap, 3), 128, np.uint8), t]
    return np.hstack(out)


def trace_crop(img224):
    if img224 is None:
        return trace_empty("Check a crop first, then press Trace this crop.")
    try:
        x = tf.convert_to_tensor(img224[None].astype("float32"))
        h = x
        for l in _pre_layers:
            h = l(h, training=False)
        _, p = gradcam(img224)
        top = int(np.argmax(p))

        # 1. feature maps at 5 depths
        stage_items, shapes = [], []
        if _feat_model is not None:
            feats = _feat_model(h, training=False)
            feats = feats if isinstance(feats, (list, tuple)) else [feats]
            for (lname, depth, what), f in zip(_stages, feats):
                f = f[0].numpy()
                hh, ww, cc = f.shape
                shapes.append((depth, lname, f.shape))
                strongest = np.argsort(f.mean(axis=(0, 1)))[::-1][:3]
                tiles = [_tile(f.mean(-1))] + [_tile(f[..., c]) for c in strongest]
                stage_items.append((_strip(tiles),
                                    f"{depth}: {lname}, {hh}x{ww} grid, {cc} channels. Reacts to {what}. "
                                    f"Left: average of all {cc} channels, then the 3 most active channels "
                                    f"(#{', #'.join(str(int(c)) for c in strongest)}). Yellow = strong."))

        # 2. Grad-CAM for every grade
        grade_items = []
        for i in range(NUM_CLASSES):
            cam_i, _ = gradcam(img224, class_index=i)
            empty = " No area pushed towards this grade." if cam_i.max() <= 0 else ""
            grade_items.append((overlay(img224, cam_i),
                                f"{names[i]} ({classes[i]}): {_pct(float(p[i]))}.{empty}"))

        # 3. occlusion: cover one square at a time with the crop's average colour
        fill = img224.reshape(-1, 3).mean(0).astype("uint8")
        spots = range(0, IMG_SIZE[0] - OCC_PATCH + 1, OCC_STRIDE)
        batch, boxes = [], []
        for yy in spots:
            for xx in spots:
                im = img224.copy()
                im[yy:yy + OCC_PATCH, xx:xx + OCC_PATCH] = fill
                batch.append(im)
                boxes.append((yy, xx))
        po = model.predict(np.stack(batch).astype("float32"), batch_size=len(batch), verbose=0)
        drop_sum = np.zeros(IMG_SIZE, "float32")
        count = np.zeros(IMG_SIZE, "float32")
        for (yy, xx), row in zip(boxes, po):
            drop_sum[yy:yy + OCC_PATCH, xx:xx + OCC_PATCH] += p[top] - row[top]
            count[yy:yy + OCC_PATCH, xx:xx + OCC_PATCH] += 1
        drop = drop_sum / np.maximum(count, 1)
        biggest = float((p[top] - po[:, top]).max())
        occ = overlay(img224, np.clip(drop, 0, None) / (max(float(drop.max()), 1e-8)))
        occ_item = (occ, f"Hiding the red parts lowers the {names[top]} score most "
                         f"(largest drop {biggest * 100:.1f} points). Blue parts barely matter.")

        # 4. last step in numbers: score of each grade = sum over 1280 features of (average x weight) + bias
        feat_items, numbers = [], ""
        if _simple_head:
            conv = _base_net(h, training=False)[0].numpy()
            g = conv.mean(axis=(0, 1))
            W, b = _dense[0].get_weights()
            logits = g @ W + b
            contrib = g * W[:, top]
            for j in np.argsort(contrib)[::-1][:4]:
                cam_j = np.clip(conv[..., j], 0, None)
                feat_items.append((overlay(img224, cam_j / (cam_j.max() + 1e-8)),
                                   f"Feature #{j}: average {g[j]:.2f} x weight {W[j, top]:+.2f} "
                                   f"= {contrib[j]:+.2f} towards {names[top]}"))
            rows = "".join(
                f'<tr{" class=sv-top" if i == top else ""}><td>{names[i]}</td><td>{logits[i]:+.2f}</td>'
                f'<td>{_pct(float(p[i]))}</td></tr>' for i in range(NUM_CLASSES))
            pos = float(contrib[contrib > 0].sum())
            share = float(np.sort(contrib)[::-1][:10].sum()) / pos if pos > 0 else 0
            numbers = (f'<table class="sv-table"><tr><th>Grade</th><th>Score (logit)</th><th>Probability</th></tr>'
                       f'{rows}</table><div class="sv-sub">Each score is the 1280 feature averages times '
                       f'that grade\'s weights, plus a bias. Softmax then turns the scores into probabilities. '
                       f'The top 10 features give {share:.0%} of the positive push towards {names[top]}.</div>')

        steps = [("Input", "Your crop, resized to 224 x 224 x 3 and enhanced (bilateral filter + CLAHE)")]
        steps.append(("Scale", "Pixel values 0 to 255 become -1 to 1 (Rescaling layer)"))
        for depth, lname, shp in shapes:
            steps.append((f"MobileNetV2 ({depth.lower()})", f"{lname}: {shp[0]} x {shp[1]} x {shp[2]}"))
        if _simple_head:
            steps.append(("Pooling", f"Each of the {_dense[0].get_weights()[0].shape[0]} feature maps is "
                                     "averaged to one number (GlobalAveragePooling)"))
            steps.append(("Dense", "One score per grade: features x weights + bias"))
            steps.append(("Softmax", f"Scores become probabilities: {names[top]} {_pct(float(p[top]))}"))
        chain = "".join(f'<li><b>{a}</b><span>{b_}</span></li>' for a, b_ in steps)
        html = (f'<div class="sv-trace"><div class="sv-h">The path from photo to answer</div>'
                f'<ol class="sv-chain">{chain}</ol>{numbers}</div>')
        return html, stage_items or None, grade_items, [occ_item], feat_items or None
    except Exception as e:
        print("Trace failed:", e)
        return trace_empty(f"The trace could not run on this crop ({type(e).__name__}). The result above is unaffected.")


# ----------------------------------------------------------------------------------------------
# Look: day (light) is the default, night (dark) is one click away.
# Day colours go in Gradio's light theme and night colours in its dark theme, so Gradio's
# own parts (editor, images, buttons) switch together with ours when the "dark" class flips.
# ----------------------------------------------------------------------------------------------
def _icon(path_d):
    # small line icon as a CSS mask (inline SVG, nothing loaded from the web)
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
           f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{path_d}</svg>")
    return "url(\"data:image/svg+xml;utf8," + svg.replace("<", "%3C").replace(">", "%3E").replace("#", "%23") + "\")"


ICON_UPLOAD = _icon("<path d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/><path d='M17 8l-5-5-5 5'/><path d='M12 3v12'/>")
ICON_CAMERA = _icon("<path d='M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z'/>"
                    "<circle cx='12' cy='13' r='4'/>")
ICON_CLEAR  = _icon("<path d='M3 12a9 9 0 1 0 3-6.7'/><path d='M3 3v6h6'/>")
ICON_SCAN   = _icon("<path d='M4 8V6a2 2 0 0 1 2-2h2'/><path d='M16 4h2a2 2 0 0 1 2 2v2'/>"
                    "<path d='M20 16v2a2 2 0 0 1-2 2h-2'/><path d='M8 20H6a2 2 0 0 1-2-2v-2'/><path d='M7 12h10'/>")
ICON_SUN    = _icon("<circle cx='12' cy='12' r='4'/><path d='M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4"
                    "M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4'/>")
ICON_MOON   = _icon("<path d='M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z'/>")

LOGO = """<svg width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">
<path d="M16 14C14.5 9 11 6.5 5 6.5M16 14C17.5 9 21 6.5 27 6.5M16 14V3.5" stroke="#f5a524" stroke-width="2.2"
 fill="none" stroke-linecap="round"/>
<g fill="#f5a524"><circle cx="16" cy="19.5" r="4.2"/><circle cx="10.3" cy="16.8" r="3.3"/>
<circle cx="21.7" cy="16.8" r="3.3"/><circle cx="12.6" cy="25.6" r="3.2"/><circle cx="19.4" cy="25.6" r="3.2"/></g></svg>"""

BRAND = f"""<div class="sv-brand">{LOGO}<span class="sv-name">SawitVision</span>
<span class="sv-sep"></span><span class="sv-tag">Oil palm ripeness</span></div>"""

LEGEND_V = """<div class="sv-legend"><div class="sv-h">Influence</div><div class="sv-legend-body">
<div class="sv-gradient"></div><div class="sv-legend-labels"><span class="sv-hi">High</span>
<span>Medium</span><span class="sv-lo">Low</span></div></div></div>"""

LEGEND_H = """<div class="sv-legend-h"><b>Grad-CAM</b><span>Low influence</span><div class="sv-gradient-h"></div>
<span>High influence</span></div>"""

FOOTER = """<div class="sv-footer"><span>MobileNetV2 &middot; 224 &times; 224 px &middot; 3 grades</span>
<span>Student project (UNIMAS). Photos are only used to give the answer and are not kept.</span></div>"""

DAY   = dict(bg="#eef1ee", card="#ffffff", card2="#ffffff", line="#e2e7e3", text="#17241f", muted="#6a7b74",
             btn="#f3f6f4", btn_hover="#e9eeeb", btn_line="#d7ded9", accent="#e6f2eb")
NIGHT = dict(bg="#0b1512", card="#111d19", card2="#0d1714", line="#22332d", text="#e8f0ec", muted="#93a8a0",
             btn="#17241f", btn_hover="#1e2e28", btn_line="#2c3f38", accent="#1c2a25")


def _theme_vars(c):
    return {
        "body_background_fill": c["bg"], "body_text_color": c["text"], "body_text_color_subdued": c["muted"],
        "background_fill_primary": c["card"], "background_fill_secondary": c["card2"],
        "block_background_fill": c["card2"], "block_border_color": c["line"],
        "block_label_background_fill": c["card"], "block_label_text_color": c["muted"],
        "border_color_primary": c["line"], "color_accent_soft": c["accent"],
        "button_secondary_background_fill": c["btn"], "button_secondary_background_fill_hover": c["btn_hover"],
        "button_secondary_text_color": c["text"], "button_secondary_border_color": c["btn_line"],
        "input_background_fill": c["card2"],
    }


theme = gr.themes.Base(
    primary_hue=gr.themes.colors.green,
    neutral_hue=gr.themes.colors.gray,
    font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
    font_mono=["ui-monospace", "SFMono-Regular", "monospace"],
).set(**_theme_vars(DAY), **{k + "_dark": v for k, v in _theme_vars(NIGHT).items()})

CSS = f"""
/* ---------- colours: day first, night under .dark ---------- */
:root {{
  --sv-bg:{DAY['bg']}; --sv-card:{DAY['card']}; --sv-card-top:#ffffff; --sv-line:{DAY['line']};
  --sv-text:{DAY['text']}; --sv-strong:#10201a; --sv-muted:{DAY['muted']};
  --sv-head-bg:#0d4a33; --sv-head-text:#ffffff; --sv-head-muted:#b5d3c4; --sv-head-line:transparent;
  --sv-editor-bg:#123228;
  --sv-check-bg:#0f6b45; --sv-check-bg2:#0f6b45; --sv-check-text:#ffffff; --sv-check-shadow:rgba(15,107,69,0.18);
  --sv-up-bg:#e8f3ec; --sv-up-line:#b9dcc7; --sv-up-text:#0f5c3c;
  --sv-unripe:#7d3c98; --sv-ripe:#e8590c; --sv-overripe:#c92a2a;
  --sv-track:#ececec; --sv-ring-track:#eeeeee; --sv-other:#c7cfcb; --sv-top-row:transparent;
  --sv-badge:#1c8a52; --sv-badge-bg:#e5f4ea; --sv-badge-line:#c4e5d0;
  --sv-warn:#b7791f; --sv-hi:#c0392b; --sv-lo:#1e5fbf; --sv-shadow:0 1px 3px rgba(16,32,26,0.06);
}}
.dark {{
  --sv-bg:{NIGHT['bg']}; --sv-card:{NIGHT['card']}; --sv-card-top:#14221d; --sv-line:{NIGHT['line']};
  --sv-text:{NIGHT['text']}; --sv-strong:#ffffff; --sv-muted:{NIGHT['muted']};
  --sv-head-bg:transparent; --sv-head-text:#ffffff; --sv-head-muted:{NIGHT['muted']}; --sv-head-line:{NIGHT['line']};
  --sv-editor-bg:#070d0b;
  --sv-check-bg:#ffb24d; --sv-check-bg2:#ff9a2e; --sv-check-text:#2a1704; --sv-check-shadow:rgba(255,154,46,0.18);
  --sv-up-bg:#163126; --sv-up-line:#2f6b4a; --sv-up-text:#b9f5cf;
  --sv-unripe:#c4a1ff; --sv-ripe:#ffa94d; --sv-overripe:#ff6b6b;
  --sv-track:#25332e; --sv-ring-track:#24342e; --sv-other:#55665f; --sv-top-row:rgba(255,255,255,0.05);
  --sv-badge:#4ade80; --sv-badge-bg:rgba(74,222,128,0.12); --sv-badge-line:rgba(74,222,128,0.25);
  --sv-warn:#fbbf24; --sv-hi:#ff8a80; --sv-lo:#90caf9; --sv-shadow:none;
}}

.gradio-container {{ max-width: 1180px !important; margin: 0 auto !important; background: var(--sv-bg) !important; }}
footer {{ display: none !important; }}

/* ---------- header ---------- */
.sv-header {{ background: var(--sv-head-bg) !important; border: none !important;
             border-bottom: 1px solid var(--sv-head-line) !important; border-radius: 14px !important;
             padding: 10px 14px !important; margin-bottom: 6px; align-items: center !important; }}
.dark .sv-header {{ border-radius: 0 !important; padding: 6px 4px 14px !important; }}
.sv-brand {{ display:flex; align-items:center; gap:10px; }}
.sv-name {{ white-space: nowrap; font-size: 22px; font-weight: 800; color: var(--sv-head-text); letter-spacing: -0.3px; }}
.sv-sep {{ width:1px; height:18px; background: var(--sv-head-muted); opacity: .5; margin: 0 6px; }}
.sv-tag {{ color: var(--sv-head-muted); font-size: 14px; white-space: nowrap; }}
#sv-mode {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; margin-left: auto;
           padding: 6px 12px !important; font-size: 13px !important; border-radius: 9px !important;
           background: transparent !important; color: var(--sv-head-text) !important;
           border: 1px solid rgba(255,255,255,0.35) !important; }}
#sv-mode::before {{ content:""; display:inline-block; width:15px; height:15px; margin-right:6px; vertical-align:-2px;
  background: currentColor; -webkit-mask: {ICON_MOON} no-repeat center/contain; mask: {ICON_MOON} no-repeat center/contain; }}
#sv-mode::after {{ content: "Night"; }}
.dark #sv-mode::before {{ -webkit-mask-image: {ICON_SUN}; mask-image: {ICON_SUN}; }}
.dark #sv-mode::after {{ content: "Day"; }}
#sv-mode {{ font-size: 0 !important; }}
#sv-mode::after {{ font-size: 13px; }}

/* ---------- cards ---------- */
.sv-card {{ background: linear-gradient(180deg, var(--sv-card-top) 0%, var(--sv-card) 100%) !important;
           border: 1px solid var(--sv-line) !important; border-radius: 16px !important; padding: 16px !important;
           box-shadow: var(--sv-shadow); }}
.sv-toolbar {{ gap: 8px !important; align-items: center; }}
.sv-toolbar button {{ flex: 0 0 auto !important; min-width: 0 !important; width: auto !important;
                     padding: 6px 12px !important; font-size: 13px !important; border-radius: 9px !important; }}
#sv-upload {{ border-color: var(--sv-up-line) !important; background: var(--sv-up-bg) !important; color: var(--sv-up-text) !important; }}
#sv-remove {{ margin-left: auto !important; background: transparent !important; border: none !important;
             color: var(--sv-muted) !important; font-size: 16px !important; box-shadow: none !important; }}
#sv-upload::before, #sv-camera::before, #sv-clear::before, #sv-check::before {{
  content:""; display:inline-block; width:15px; height:15px; margin-right:6px; vertical-align:-2px;
  background: currentColor; -webkit-mask: var(--sv-icon) no-repeat center/contain; mask: var(--sv-icon) no-repeat center/contain; }}
#sv-upload {{ --sv-icon: {ICON_UPLOAD}; }}
#sv-camera {{ --sv-icon: {ICON_CAMERA}; }}
#sv-clear  {{ --sv-icon: {ICON_CLEAR}; }}
#sv-check  {{ --sv-icon: {ICON_SCAN}; }}
#sv-editor {{ border-radius: 12px !important; overflow: hidden; background: var(--sv-editor-bg) !important; }}
.sv-hint {{ color: var(--sv-muted); font-size: 12.5px; margin: 2px 2px 0; }}
#sv-check {{ background: linear-gradient(90deg, var(--sv-check-bg), var(--sv-check-bg2)) !important;
            color: var(--sv-check-text) !important; border: none !important; font-weight: 700 !important;
            font-size: 15px !important; border-radius: 10px !important; min-height: 46px;
            box-shadow: 0 6px 18px var(--sv-check-shadow); }}
#sv-check:hover {{ filter: brightness(1.06); }}

/* ---------- result card ---------- */
.sv-result {{ color: var(--sv-text); }}
.sv-card-head {{ display:flex; justify-content:space-between; align-items:center; font-weight:700; font-size:16px; color: var(--sv-strong); }}
.sv-badge {{ font-size: 11.5px; font-weight:600; color: var(--sv-badge); background: var(--sv-badge-bg);
            border:1px solid var(--sv-badge-line); padding: 3px 10px; border-radius: 999px; }}
.sv-badge::before {{ content:"\\25CF"; font-size:8px; margin-right:6px; vertical-align: 1px; }}
.sv-badge.sv-warn {{ color: var(--sv-warn); background: rgba(251,191,36,0.12); border-color: rgba(251,191,36,0.35); }}
.sv-badge.sv-wait {{ color: var(--sv-muted); background: rgba(147,168,160,0.10); border-color: rgba(147,168,160,0.3); }}
.sv-result-main {{ display:flex; justify-content:space-between; align-items:center; gap: 12px; margin: 18px 0 8px; }}
.sv-class {{ font-size: 52px; font-weight: 800; line-height: 1.05; letter-spacing: -1px; }}
.sv-class.sv-empty {{ font-size: 30px; color: var(--sv-other); letter-spacing: 0; }}
.sv-malay {{ font-size: 17px; color: var(--sv-muted); margin-top: 4px; }}
.sv-msg {{ font-size: 13px; color: var(--sv-muted); margin-top: 10px; max-width: 300px; }}
.sv-msg.sv-err {{ color: var(--sv-warn); }}
.sv-ring {{ width: 122px; height: 122px; flex: 0 0 auto; }}
.sv-ring-track {{ stroke: var(--sv-ring-track); }}
.sv-ring-big {{ font-size: 22px; font-weight: 800; fill: var(--sv-strong); }}
.sv-ring-small {{ font-size: 10px; fill: var(--sv-muted); }}
.sv-c-unripe {{ color: var(--sv-unripe) !important; }}   .sv-stroke-unripe {{ stroke: var(--sv-unripe); }}
.sv-c-ripe {{ color: var(--sv-ripe) !important; }}       .sv-stroke-ripe {{ stroke: var(--sv-ripe); }}
.sv-c-overripe {{ color: var(--sv-overripe) !important; }} .sv-stroke-overripe {{ stroke: var(--sv-overripe); }}
.sv-bg-unripe {{ background: var(--sv-unripe); }} .sv-bg-ripe {{ background: var(--sv-ripe); }}
.sv-bg-overripe {{ background: var(--sv-overripe); }} .sv-bg-other {{ background: var(--sv-other); }}
.sv-divider {{ height:1px; background: var(--sv-line); margin: 14px 0; }}
.sv-caps {{ font-size: 11.5px; letter-spacing: 1px; text-transform: uppercase; color: var(--sv-muted); font-weight:600; margin-bottom: 6px; }}
.sv-grade {{ display:grid; grid-template-columns: 1.3fr 2fr 64px; align-items:center; gap: 14px;
            padding: 9px 10px; border-radius: 10px; }}
.sv-grade.sv-top {{ background: var(--sv-top-row); }}
.sv-grade-name b {{ display:block; font-size: 15px; color: var(--sv-strong); }}
.sv-grade-name span {{ font-size: 12px; color: var(--sv-muted); }}
.sv-bar {{ height: 8px; background: var(--sv-track); border-radius: 99px; overflow:hidden; }}
.sv-bar > div {{ height:100%; border-radius: 99px; min-width: 2px; }}
.sv-grade-pct {{ text-align:right; font-weight:700; font-size: 14px; color: var(--sv-strong); }}

/* ---------- image analysis ---------- */
.sv-title {{ font-size: 22px; font-weight: 800; color: var(--sv-strong); }}
.sv-sub {{ font-size: 12.5px; color: var(--sv-muted); margin-top: 2px; }}
.sv-h {{ font-size: 15px; font-weight: 700; color: var(--sv-strong); margin-bottom: 6px; }}
.sv-analysis img {{ border-radius: 10px; }}
.sv-legend-body {{ display:flex; gap: 12px; height: 236px; }}
.sv-gradient {{ width: 32px; border-radius: 8px;
  background: linear-gradient(180deg, #800000 0%, #ff0000 14%, #ffff00 38%, #00ffff 62%, #0000ff 86%, #00008f 100%); }}
.sv-legend-labels {{ display:flex; flex-direction:column; justify-content:space-between; font-weight:600; font-size: 14px; padding: 4px 0; color: var(--sv-text); }}
.sv-hi {{ color: var(--sv-hi); }} .sv-lo {{ color: var(--sv-lo); }}
.sv-legend-h {{ display:flex; align-items:center; justify-content:center; gap: 12px; font-size: 13px; color: var(--sv-muted); padding-top: 4px; }}
.sv-legend-h b {{ color: var(--sv-text); }}
.sv-gradient-h {{ width: 260px; max-width: 40vw; height: 8px; border-radius: 99px;
  background: linear-gradient(90deg, #00008f 0%, #0000ff 14%, #00ffff 38%, #ffff00 62%, #ff0000 86%, #800000 100%); }}
/* day: horizontal legend under the images; night: vertical legend beside them */
.sv-legend-col {{ display: none !important; }}
.dark .sv-legend-col {{ display: flex !important; }}
.dark .sv-legend-h-wrap {{ display: none !important; }}

.sv-explain {{ margin-top: 4px; }}
.sv-explain > button span, .sv-explain .label-wrap span {{ font-size: 18px !important; font-weight: 800 !important; color: var(--sv-strong) !important; }}
#sv-trace-btn {{ width: auto !important; flex: 0 0 auto !important; align-self: flex-start; }}
.sv-chain {{ list-style: none; padding: 0; margin: 6px 0 12px; display: flex; flex-wrap: wrap; gap: 6px; }}
.sv-chain li {{ border: 1px solid var(--sv-line); border-radius: 10px; padding: 6px 10px; font-size: 12.5px;
               color: var(--sv-muted); background: var(--sv-card); }}
.sv-chain li b {{ display: block; color: var(--sv-strong); font-size: 13px; }}
.sv-table {{ border-collapse: collapse; margin: 4px 0 6px; font-size: 13.5px; color: var(--sv-text); }}
.sv-table th, .sv-table td {{ border-bottom: 1px solid var(--sv-line); padding: 5px 16px 5px 0; text-align: left; }}
.sv-table th {{ color: var(--sv-muted); font-weight: 600; font-size: 12px; }}
.sv-table tr.sv-top td {{ font-weight: 800; color: var(--sv-strong); }}
.sv-footer {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap: 8px; color: var(--sv-muted); font-size: 12px; padding: 4px 4px 10px; }}
@media (max-width: 760px) {{ .sv-class {{ font-size: 40px; }} .sv-ring {{ width: 100px; height: 100px; }} }}
"""

# Day is the default (easier to read on a projector). The choice is remembered in this browser.
START_JS = """() => {
  window.__svNight = localStorage.getItem('sawit-mode') === 'night';
  const apply = () => {
    if (document.body.classList.contains('dark') !== window.__svNight)
      document.body.classList.toggle('dark', window.__svNight);
  };
  apply();
  // Gradio follows the computer's own light/dark setting; keep our choice instead
  new MutationObserver(apply).observe(document.body, {attributes: true, attributeFilter: ['class']});
}"""
TOGGLE_JS = """() => {
  window.__svNight = !document.body.classList.contains('dark');
  document.body.classList.toggle('dark', window.__svNight);
  localStorage.setItem('sawit-mode', window.__svNight ? 'night' : 'day');
}"""


# ----------------------------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------------------------
with gr.Blocks(title="SawitVision") as demo:
    original = gr.State(None)
    with gr.Row(elem_classes="sv-header"):
        gr.HTML(BRAND)
        mode_btn = gr.Button("Night", size="sm", elem_id="sv-mode")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes="sv-card"):
            with gr.Row(elem_classes="sv-toolbar"):
                upload_btn = gr.UploadButton("Upload", file_types=["image"], type="filepath",
                                             size="sm", elem_id="sv-upload")
                camera_btn = gr.Button("Camera", size="sm", elem_id="sv-camera")
                clear_btn = gr.Button("Clear loop", size="sm", elem_id="sv-clear")
                remove_btn = gr.Button("\u2715", size="sm", elem_id="sv-remove")
            camera = gr.Image(type="numpy", sources=["webcam"], label="Camera", visible=False,
                              webcam_options=gr.WebcamOptions(mirror=False), height=320)
            editor = gr.ImageEditor(type="numpy", sources=[], transforms=[], layers=False,
                                    brush=gr.Brush(colors=[LASSO_COLOUR], default_color=LASSO_COLOUR,
                                                   color_mode="fixed", default_size=6),
                                    eraser=gr.Eraser(), show_label=False, height=330, elem_id="sv-editor",
                                    placeholder="Upload or take a photo of a fruit bunch")
            gr.HTML('<div class="sv-hint">Draw a loop around one bunch. Undo is in the editor toolbar.</div>')
            check_btn = gr.Button("Check ripeness", variant="primary", size="lg", elem_id="sv-check")

        with gr.Column(scale=1, elem_classes="sv-card"):
            result = gr.HTML(render_result())

    with gr.Column(elem_classes="sv-card"):
        gr.HTML('<div class="sv-title">Image analysis</div>'
                '<div class="sv-sub">Original: your loop, resized to 224 &times; 224. '
                'Enhanced: after the bilateral filter and CLAHE, which is what the model sees. '
                'Grad-CAM: where the model looked.</div>')
        with gr.Row(elem_classes="sv-analysis"):
            with gr.Column(scale=3, min_width=150):
                gr.HTML('<div class="sv-h">Original</div>')
                img_orig = gr.Image(show_label=False, interactive=False, height=236, buttons=["fullscreen"])
            with gr.Column(scale=3, min_width=150):
                gr.HTML('<div class="sv-h">Enhanced</div>')
                img_enh = gr.Image(show_label=False, interactive=False, height=236, buttons=["fullscreen"])
            with gr.Column(scale=3, min_width=150):
                gr.HTML('<div class="sv-h">Grad-CAM</div>')
                img_cam = gr.Image(show_label=False, interactive=False, height=236, buttons=["fullscreen"])
            with gr.Column(scale=2, min_width=110, elem_classes="sv-legend-col"):
                gr.HTML(LEGEND_V)
        gr.HTML(LEGEND_H, elem_classes="sv-legend-h-wrap")

    with gr.Accordion("How the model decided", open=False, elem_classes="sv-card sv-explain"):
        gr.HTML('<div class="sv-sub">Traces the crop you just checked back through the network: what each '
                'depth of MobileNetV2 reacts to, where each grade found evidence, which parts the answer '
                'depends on, and the final sum that picks the grade. Takes a few seconds.</div>')
        trace_btn = gr.Button("Trace this crop", size="sm", elem_id="sv-trace-btn")
        trace_html = gr.HTML(trace_empty()[0])
        gr.HTML('<div class="sv-h">1. Inside MobileNetV2, from early to deep layers</div>')
        gal_stages = gr.Gallery(show_label=False, columns=1, height="auto", object_fit="contain",
                                allow_preview=True)
        with gr.Row():
            with gr.Column(scale=3):
                gr.HTML('<div class="sv-h">2. Grad-CAM for each grade</div>')
                gal_grades = gr.Gallery(show_label=False, columns=3, height="auto", object_fit="contain")
            with gr.Column(scale=1, min_width=200):
                gr.HTML('<div class="sv-h">3. Occlusion test</div>')
                gal_occ = gr.Gallery(show_label=False, columns=1, height="auto", object_fit="contain")
        gr.HTML('<div class="sv-h">4. Features that added most to the chosen grade</div>')
        gal_feats = gr.Gallery(show_label=False, columns=4, height="auto", object_fit="contain")

    gr.HTML(FOOTER)

    last_crop = gr.State(None)
    trace_outs = [trace_html, gal_stages, gal_grades, gal_occ, gal_feats]
    outs = [result, img_orig, img_enh, img_cam, last_crop, *trace_outs]
    mode_btn.click(None, js=TOGGLE_JS)
    upload_btn.upload(load_upload, inputs=upload_btn, outputs=[editor, original, *outs])
    camera_btn.click(show_camera, outputs=camera)
    camera.change(load_camera, inputs=camera, outputs=[editor, original, *outs, camera])
    clear_btn.click(clear_loop, inputs=original, outputs=editor)
    remove_btn.click(remove_photo, outputs=[editor, original, *outs, camera])
    check_btn.click(classify_lasso, inputs=[editor, original], outputs=outs)
    trace_btn.click(trace_crop, inputs=last_crop, outputs=trace_outs)

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch(theme=theme, css=CSS, js=START_JS)
