# CELL 10b - Trace one photo back through the network ("open the black box")
# Run after CELL 10 (it uses model, sawit_preprocess, gradcam and overlay from the cells above).
# Also works after the Drive load cell. Shows, for one photo:
#   1. what each depth of MobileNetV2 reacts to (feature maps, early -> deep)
#   2. Grad-CAM for each of the 3 grades
#   3. an occlusion test: hide one square at a time and see how much the score drops
#   4. the last step in numbers: score per grade = sum of (feature average x weight) + bias, then softmax
import numpy as np, cv2, matplotlib.pyplot as plt, tensorflow as tf

try:
    names
except NameError:
    names = ["Unripe", "Ripe", "Overripe"]
GRADES_MS = ["Belum Masak", "Masak", "Terlalu Masak"]

STAGES = [("Conv1_relu", "Early: edges, colour"), ("block_3_expand_relu", "Early-middle: small textures"),
          ("block_6_expand_relu", "Middle: fruitlet-sized shapes"), ("block_13_expand_relu", "Deep: larger parts"),
          ("out_relu", "Last: 1280 high-level features")]

# Find the nested MobileNetV2 and the layers before / after it, whatever they are called
_L = [l for l in model.layers if not isinstance(l, tf.keras.layers.InputLayer)]
_bi = next(i for i, l in enumerate(_L) if isinstance(l, tf.keras.Model) and "mobilenet" in l.name.lower())
_base_net, _pre, _head = _L[_bi], _L[:_bi], _L[_bi + 1:]
_stages = [s for s in STAGES if s[0] in {l.name for l in _base_net.layers}]
_feat_model = tf.keras.Model(_base_net.inputs, [_base_net.get_layer(s[0]).output for s in _stages])
_dense = [l for l in _head if isinstance(l, tf.keras.layers.Dense)]


def _to_base_input(img224):
    h = tf.convert_to_tensor(img224[None].astype("float32"))
    for l in _pre:                       # augmentation (off at inference) + Rescaling to -1..1
        h = l(h, training=False)
    return h


def trace_photo(photo, title=None):
    """photo: a file path, or an RGB uint8 array (for example a crop). It is preprocessed like training."""
    rgb = cv2.cvtColor(cv2.imread(photo), cv2.COLOR_BGR2RGB) if isinstance(photo, str) else np.asarray(photo)[..., :3]
    img = sawit_preprocess(rgb)
    h = _to_base_input(img)
    p = model.predict(img[None].astype("float32"), verbose=0)[0]
    top = int(p.argmax())
    print(title or "", f"-> {names[top]} ({p[top]:.1%})", "| " + "  ".join(f"{n} {v:.1%}" for n, v in zip(names, p)))

    # 1. feature maps at 5 depths: average of all channels + the 3 most active channels
    feats = _feat_model(h, training=False)
    feats = feats if isinstance(feats, (list, tuple)) else [feats]
    fig, axes = plt.subplots(len(feats), 5, figsize=(13, 2.7 * len(feats)))
    for r, ((lname, what), f) in enumerate(zip(_stages, feats)):
        f = f[0].numpy()
        axes[r, 0].imshow(img); axes[r, 0].set_ylabel(f"{what}\n{lname}\n{f.shape[0]}x{f.shape[1]}x{f.shape[2]}", fontsize=9)
        axes[r, 1].imshow(f.mean(-1), cmap="viridis"); axes[r, 1].set_title("average of all channels", fontsize=9)
        for k, c in enumerate(np.argsort(f.mean((0, 1)))[::-1][:3]):
            axes[r, 2 + k].imshow(f[..., c], cmap="viridis"); axes[r, 2 + k].set_title(f"channel #{c}", fontsize=9)
        for a in axes[r]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("1. Inside MobileNetV2, early to deep (yellow = strong response)"); plt.tight_layout(); plt.show()

    # 2. Grad-CAM for every grade + 3. occlusion test
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
    for i in range(len(names)):
        cam_i, _ = gradcam(img, class_index=i)
        axes[i].imshow(overlay(img, cam_i)); axes[i].set_title(f"Grad-CAM {names[i]}: {p[i]:.1%}")
    PATCH, STRIDE = 56, 28
    fill = img.reshape(-1, 3).mean(0).astype("uint8")
    spots = range(0, 224 - PATCH + 1, STRIDE)
    boxes = [(y, x) for y in spots for x in spots]
    batch = []
    for y, x in boxes:
        im = img.copy(); im[y:y + PATCH, x:x + PATCH] = fill; batch.append(im)
    po = model.predict(np.stack(batch).astype("float32"), batch_size=len(batch), verbose=0)
    drop, cnt = np.zeros((224, 224)), np.zeros((224, 224))
    for (y, x), row in zip(boxes, po):
        drop[y:y + PATCH, x:x + PATCH] += p[top] - row[top]; cnt[y:y + PATCH, x:x + PATCH] += 1
    drop = np.clip(drop / cnt, 0, None)
    axes[3].imshow(overlay(img, drop / (drop.max() + 1e-8)))
    axes[3].set_title(f"Occlusion: red = hiding it drops {names[top]}\n(largest drop {(p[top] - po[:, top]).max() * 100:.1f} points)", fontsize=10)
    for a in axes:
        a.axis("off")
    plt.tight_layout(); plt.show()

    # 4. last step in numbers (only for the training head GAP -> Dropout -> Dense(3))
    if len(_dense) == 1 and isinstance(_head[0], tf.keras.layers.GlobalAveragePooling2D):
        conv = _base_net(h, training=False)[0].numpy()          # 7 x 7 x 1280
        g = conv.mean((0, 1))                                    # 1280 numbers
        W, b = _dense[0].get_weights()
        logits = g @ W + b
        sm = np.exp(logits - logits.max()); sm /= sm.sum()
        print("\nScore per grade = sum of 1280 (feature average x weight) + bias, then softmax:")
        for i, n in enumerate(names):
            print(f"  {n:9s} score {logits[i]:+7.2f}  -> probability {sm[i]:.1%}")
        contrib = g * W[:, top]
        best = np.argsort(contrib)[::-1][:4]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
        for a, j in zip(axes, best):
            m = np.clip(conv[..., j], 0, None)
            a.imshow(overlay(img, m / (m.max() + 1e-8))); a.axis("off")
            a.set_title(f"Feature #{j}\n{g[j]:.2f} x {W[j, top]:+.2f} = {contrib[j]:+.2f} for {names[top]}", fontsize=10)
        fig.suptitle(f"4. The 4 features that added most to {names[top]}"); plt.tight_layout(); plt.show()


# Example: one test photo of each grade (needs te_p / te_y from CELL 3); or call trace_photo("your_photo.jpg")
try:
    for k in range(len(names)):
        i = int(np.where(np.array(te_y) == k)[0][0])
        trace_photo(te_p[i], title=f"Test photo, true grade {names[k]}")
except NameError:
    print('No test set in memory. Use: trace_photo("path/to/photo.jpg")')
