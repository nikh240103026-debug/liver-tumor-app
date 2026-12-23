# Liver tumor app, online version. Run with:  streamlit run app.py
# Same as ../app.py, but without the parts that need the dataset folder (the test-patient viewer and
# the Performance and Dataset pages), because the dataset is not uploaded. What is left needs only
# the model file: upload a CT slice, get the model's prediction, optionally compare with the doctor's mask.
# This file = model + pages. How things look (colours, CSS) lives in ui.py.

import numpy as np
import streamlit as st
import torch
from PIL import Image

import config
import ui
from predict import MIN_PIXELS, device, level_from_percent, load_model

S = config.IMG_SIZE
RESIZE = Image.Resampling.BILINEAR      # must match load_image() in data.py, which training uses


# Part A: connecting the model

@st.cache_resource(show_spinner="Loading the model…")      # load the model ONCE and keep it in memory
def get_model():
    return load_model()


def read_image(source):
    """(image for the model, liver area). The liver is counted exactly like liver_mask() in predict.py."""
    grey = Image.open(source).convert("L")
    return np.array(grey.resize((S, S), RESIZE)), np.array(grey.resize((S, S))) > 0


def run_model(images):
    """(N, H, W) grey images -> (N, H, W) masks, 1 = tumor."""
    model, _ = get_model()
    x = torch.from_numpy(np.asarray(images) / 255.0).float()[:, None].to(device)   # (N, 1, H, W)
    with torch.no_grad():
        return model(x).argmax(1).cpu().numpy()


def dice_score(inter, pred, true):
    return float((2 * inter + 1) / (pred + true + 1))


# Part B: the Viewer page

def dice_text(inter, pred, true):
    """Dice only means something if the doctor marked a tumor."""
    if true == 0:
        return "Both clear" if pred == 0 else "No tumor to match"
    return f"{dice_score(inter, pred, true):.3f}"


def show_masks(title, img, box, pred, true):
    """CT, doctor's mask, model's mask, and a map of where the two masks differ."""
    p, t = pred == 1, true == 1
    ui.stage([
        (title, "CT slice", ui.paint(img, box)),
        (ui.key("Doctor's mask", ui.DOCTOR_ON_BLACK), "Tumor marked by the doctor",
         ui.paint(img, box, [(true, ui.DOCTOR_RGB, 0.4)])),
        (ui.key("Model's mask", ui.MODEL), "Tumor found by the model",
         ui.paint(img, box, [(pred, ui.MODEL_RGB, 0.4)])),
        ("Difference", "Where the doctor and the model agree and differ",
         ui.paint(img, box, [(p & t, ui.BOTH_RGB, 0.55), (p & ~t, ui.ONLY_MODEL_RGB, 0.55),
                             (~p & t, ui.ONLY_DOCTOR_RGB, 0.55)], outline=False))])
    st.html('<div class="legend"><b>Difference:</b>' + ui.key("Both marked tumor", ui.BOTH)
            + ui.key("Only the model (false alarm)", ui.ONLY_MODEL)
            + ui.key("Only the doctor (missed by the model)", ui.ONLY_DOCTOR) + "</div>")


def show_plain_masks(title, img, box, pred, true=None):
    """CT slice and the masks as plain black and white pictures (white = tumor), no colours on the scan."""
    def plain(mask):
        return ui.paint(np.zeros_like(img), box, [(mask, (255, 255, 255), 1)], outline=False)

    panes = [(title, "CT slice without any marking", ui.paint(img, box))]
    if true is not None:
        panes.append(("Doctor's mask", "Doctor's mask, tumor in white", plain(true)))
    panes.append(("Model's predicted mask", "Model's predicted mask, tumor in white", plain(pred)))
    ui.stage(panes)
    st.html('<p class="lead">In the masks, white is tumor and black is everything else.</p>')


def colour_section():
    """Closed until it is clicked. The coloured pictures are only made while it is open."""
    return st.expander("Show in colour on the scan", key="colour", on_change="rerun")


def metric_values(n_pixels, pred, true, inter):
    """All pixel metrics from the counts (+1 in Dice and IoU, as in training). A dash means the metric has nothing to measure."""
    tp, fp, fn = int(inter), int(pred - inter), int(true - inter)
    tn = int(n_pixels) - tp - fp - fn

    def ratio(a, b):
        return f"{a / b:.4f}" if b else "–"

    has_tumor = true > 0
    return [ratio(2 * tp + 1, 2 * tp + fp + fn + 1) if has_tumor else "–", ratio(tp + 1, tp + fp + fn + 1) if has_tumor else "–",
            ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(tn, tn + fp), ratio(tp + tn, tp + fp + fn + tn),
            f"{tp:,}", f"{fp:,}", f"{fn:,}", f"{tn:,}"]


def show_comparison(scopes):
    """scopes = [(name, number of slices, liver, pred, true, inter), ...]"""
    names = ["Dice", "IoU", "Precision", "Recall (sensitivity)", "Specificity", "Accuracy",
             "Tumor in both masks (TP)", "Only the model (FP)", "Only the doctor, missed (FN)", "Tumor in neither (TN)"]
    columns = [metric_values(n * S * S, pred, true, inter) for _, n, _, pred, true, inter in scopes]
    left, right = st.columns(2, gap="large")
    with left:
        st.html("<h2>All metrics</h2>")
        ui.table([s[0] for s in scopes], list(zip(names[:6], *[c[:6] for c in columns])))
    with right:
        st.html("<h2>What is different (pixels)</h2>")
        ui.table([s[0] for s in scopes], list(zip(names[6:], *[c[6:] for c in columns])))
    st.html("<h2>Doctor against model</h2>")
    rows = []
    for name, _, liver, pred, true, _ in scopes:
        t_pct, p_pct = true / max(liver, 1) * 100, pred / max(liver, 1) * 100
        rows += [(f"{name}: tumor pixels", f"{int(true):,}", f"{int(pred):,}", f"{int(pred - true):+,}"),
                 (f"{name}: tumor share of liver", f"{t_pct:.2f}%", f"{p_pct:.2f}%", f"{p_pct - t_pct:+.2f}%"),
                 (f"{name}: tumor level", level_from_percent(t_pct, true), level_from_percent(p_pct, pred),
                  "Same" if level_from_percent(t_pct, true) == level_from_percent(p_pct, pred) else "Different")]
    ui.table(["Doctor", "Model", "Difference"], rows)


def show_findings(scope, liver, pred, true=None, inter=None):
    pct = pred / max(liver, 1) * 100
    level = level_from_percent(pct, pred)
    rows = [(ui.key("Model", ui.MODEL), f"{level}, {pct:.1f}%")]
    true_pct = None
    if true is not None:
        true_pct = true / max(liver, 1) * 100
        rows += [(ui.key("Doctor", ui.DOCTOR, filled=False), f"{level_from_percent(true_pct, true)}, {true_pct:.1f}%"),
                 ("Overlap (Dice)", dice_text(inter, pred, true))]
    rows.append(("Model pixels", f"{int(pred):,}"))
    ui.findings(f"{scope}, model's estimate", level, pct, rows, true_pct)


def read_uploaded_mask(source):
    """Works for 0/1 masks (like this dataset) and for 0/255 masks, also when saved as JPG."""
    m = np.array(Image.open(source).convert("L").resize((S, S), Image.Resampling.NEAREST))
    return (m > (0 if m.max() <= 1 else 127)).astype(np.int64)


def looks_like_scan(source):
    """A CT slice has many grey pixels, a mask is only black and white. Unreadable files count as a scan."""
    try:
        grey = np.array(Image.open(source).convert("L"))
    except OSError:
        return True
    return ((grey > 30) & (grey < 225)).mean() > 0.02


def compare_upload(file, mask_file, img, liver, box, pred):
    try:
        true = read_uploaded_mask(mask_file)
        same_size = Image.open(file).size == Image.open(mask_file).size
    except OSError:
        st.error("The mask can't be read as an image. Export it again as PNG and retry.")
        return
    if not same_size:
        st.warning("The CT slice and the mask have different sizes. Check that they belong to the same slice.")
    if looks_like_scan(mask_file):
        st.warning("The second file has many grey pixels, so it looks like a scan and not a mask. "
                   "A mask is only black and white.")
    p, t = pred == 1, true == 1
    show_plain_masks("Your scan", img, box, pred, true)
    colour = colour_section()
    if colour.open:
        with colour:
            show_masks("Your scan", img, box, pred, true)
    show_comparison([("This slice", 1, liver.sum(), p.sum(), t.sum(), (p & t).sum())])


def upload_view():
    left, right = st.columns(2, gap="large")
    file = left.file_uploader("CT slice, with everything except the liver black",
                              type=["png", "jpg", "jpeg"])
    mask_file = right.file_uploader("Doctor's mask (optional, only to compare)", type=["png", "jpg", "jpeg"])
    if not file and not mask_file:
        st.info("Upload a CT slice to get the model's prediction. The doctor's mask is optional.")
        return
    if not file:                         # only the second box was used
        if not looks_like_scan(mask_file):
            st.info("This is a mask, so there is no scan for the model to look at. Upload the CT slice too.")
            return
        file, mask_file = mask_file, None    # a scan in the wrong box: predict on it anyway
    try:
        img, liver = read_image(file)
    except OSError:                      # also covers "not an image"
        st.error("This file can't be read as an image. Export the slice again as PNG and retry.")
        return
    if liver.mean() > 0.6:
        st.warning("This looks like a full CT slice. The model was trained on slices where everything except the "
                   "liver is black, so the result below is not reliable.")
    pred = run_model([img])[0]
    box = ui.square_crop(liver)
    if mask_file:
        compare_upload(file, mask_file, img, liver, box, pred)
        return
    scans, side = st.columns([3.4, 1], gap="large")
    with scans:
        show_plain_masks("Your scan", img, box, pred)
        colour = colour_section()
        if colour.open:
            with colour:
                ui.stage([("Your scan", "Uploaded CT slice", ui.paint(img, box)),
                          (ui.key("Model", ui.MODEL), "Tumor found by the model",
                           ui.paint(img, box, [(pred, ui.MODEL_RGB, 0.4)]))])
    with side:
        show_findings("Your slice", liver.sum(), (pred == 1).sum())
    st.info("This is the model's prediction. Add the doctor's mask to also see Dice, IoU and the difference map.")


def viewer_page():
    ui.heading("Scan viewer", "Upload a CT slice to see where the model finds tumor, "
                              "and add the doctor's mask to compare the two.")
    upload_view()
    st.html('<p class="note">Model file: '
            f'{config.MODEL_FILE.relative_to(config.ROOT).as_posix()}. Student research project. Not for diagnosis.</p>')


# Part C: Training curves and About pages

def curves_page():
    ui.heading("Training curves", "How the model improved over 150 epochs of training on Kaggle.")
    ui.stats([
        ("150", "Epochs", "The last epoch was also the best one on validation."),
        ("0.9295", "Train Dice", "At epoch 150."),
        ("0.9232", "Validation Dice", "At epoch 150, the highest of all epochs."),
        ("0.7751", "Overall test Dice", "On 26 test patients."),
    ])
    st.image(str(config.ROOT / "images" / "training_curves.png"), width="stretch",
             caption="Blue is training, orange is validation. The learning rate was halved at epochs 94 and 146.",
             alt="Six line charts over 150 epochs: loss falls, while Dice, IoU, pixel accuracy and recall rise "
                 "and level off; the learning rate drops in two steps")


def about_page():
    ui.heading("How it works", "A U-Net looks at one CT slice and decides, pixel by pixel, what is tumor.")
    diagram = config.ROOT / "images" / "unet_architecture.png"
    if diagram.exists():
        st.image(str(diagram), width="stretch", alt="U-Net: encoder, bottleneck and decoder with skip connections")
    a, b, c = st.columns(3, gap="large")
    a.markdown(f"""
## Model
- **Architecture:** U-Net (encoder–decoder CNN with skip connections), {config.BASE_CHANNELS} base channels
- **Input:** one grey CT slice, resized to {S}×{S}
- **Loss:** CrossEntropy + Dice
- **Optimizer:** Adam, learning rate {config.LR}
- **Epochs:** {150 if config.MODEL_FILE == config.KAGGLE_MODEL else config.EPOCHS}
- **Hardware:** {"Kaggle GPU" if config.MODEL_FILE == config.KAGGLE_MODEL else "NVIDIA RTX 3050 6 GB"}, mixed precision
""")
    b.markdown(f"""
## Tumor level
Tumor share = tumor pixels ÷ liver pixels. Every pixel that isn't black counts as liver.

| Level | Tumor share of liver |
|---|---|
| No tumor | fewer than {MIN_PIXELS} tumor pixels |
| Low | under 5% |
| Medium | 5% to 20% |
| High | 20% or more |

These are working limits, not clinical standards.
""")
    c.markdown("""
## Limitations
- Very small tumors (under about 0.2% of the liver) are often missed.
- The model sees one slice at a time, so it can't use the slices above and below.
- It expects slices where everything except the liver is already black.
""")


# Part D: start the app

st.set_page_config(page_title="Liver Tumor Segmentation", page_icon="🩺", layout="wide")
st.html(ui.CSS)
st.logo(ui.LOGO, size="large")
st.navigation([st.Page(viewer_page, title="Viewer", default=True),
               st.Page(curves_page, title="Training curves", url_path="curves"),
               st.Page(about_page, title="How it works", url_path="about")], position="top").run()
