# SawitVision: oil palm FFB ripeness demo for Hugging Face Spaces (Gradio SDK)
# Same model, preprocessing and lasso demo as cell B of SawitVision_Friday_demo.ipynb,
# but the model is loaded from a file in this Space instead of Google Drive.
import os
import numpy as np
import cv2
import tensorflow as tf
import gradio as gr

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


def load_photo(photo):
    if photo is None:
        return None, None
    img = _rgb(photo)
    return {"background": img, "layers": [], "composite": img}, img


def clear_selection(original):
    if original is None:
        return None
    return {"background": original, "layers": [], "composite": original}


def classify_lasso(editor_value, original):
    if original is None:
        return None, None, None, None, "Upload or take a photo first (box 1)."
    stroke = _stroke_mask(editor_value, original.shape)
    region = _lasso_region(stroke) if stroke.any() else None
    if region is None:
        return None, None, None, None, "Draw a loop around the fruitlets in box 2 first."
    x, y, w, h = cv2.boundingRect(region)
    if min(w, h) < 32:
        return None, None, None, None, "The selected area is too small. Draw a bigger loop."

    crop = original[y:y + h, x:x + w].copy()
    if KEEP_ONLY_LASSO:
        inside = region[y:y + h, x:x + w] > 0
        crop[~inside] = crop[inside].mean(axis=0).astype("uint8")

    shown = original.copy()
    outline, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(shown, outline, -1, (0, 255, 0), max(2, original.shape[1] // 200))

    before = cv2.resize(crop, IMG_SIZE, interpolation=cv2.INTER_AREA)
    after = sawit_preprocess(crop)
    cam, p = gradcam(after)
    top = int(p.argmax())
    msg = f"Selected region: {names[top]} ({p[top]:.0%} confidence), {w}x{h} px"
    if p[top] < CONF_FLOOR:
        msg += ". Low confidence: draw a tighter loop around the fruitlets or retake in better light."
    side_by_side = np.hstack([before, np.full((IMG_SIZE[1], 6, 3), 255, np.uint8), after])
    return shown, side_by_side, {names[i]: float(p[i]) for i in range(NUM_CLASSES)}, overlay(after, cam), msg


with gr.Blocks(title="SawitVision") as demo:
    gr.Markdown("## SawitVision: oil palm FFB ripeness\n"
                "1. Add a photo. 2. Draw a loop around the fruitlets (Undo in the toolbar, or Clear selection). "
                "3. Press **Check ripeness**.\n\n"
                "A student project (MobileNetV2, 3 grades: Unripe, Ripe, Overripe). Photos are only used to "
                "give the answer and are not kept by the app.")
    original = gr.State(None)
    with gr.Row():
        with gr.Column():
            photo = gr.Image(type="numpy", sources=["upload", "webcam"], label="1. Photo")
            editor = gr.ImageEditor(type="numpy", sources=[], transforms=[], layers=False,
                                    brush=gr.Brush(colors=[LASSO_COLOUR], default_color=LASSO_COLOUR,
                                                   color_mode="fixed", default_size=6),
                                    eraser=gr.Eraser(), label="2. Draw a loop around the fruitlets")
            with gr.Row():
                clear_btn = gr.Button("Clear selection")
                check_btn = gr.Button("Check ripeness", variant="primary")
        with gr.Column():
            outlined = gr.Image(label="Your selection")
            pre = gr.Image(label="Selected region: raw (left) vs preprocessed (right)")
            lab = gr.Label(num_top_classes=NUM_CLASSES, label="Ripeness of selected region")
            cam_img = gr.Image(label="Grad-CAM: where the model looked")
            txt = gr.Textbox(label="Result")

    photo.change(load_photo, inputs=photo, outputs=[editor, original])
    clear_btn.click(clear_selection, inputs=original, outputs=editor)
    check_btn.click(classify_lasso, inputs=[editor, original], outputs=[outlined, pre, lab, cam_img, txt])

demo.queue(max_size=20)

if __name__ == "__main__":
    demo.launch()
