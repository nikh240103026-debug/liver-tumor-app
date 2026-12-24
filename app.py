# Liver tumor app. Run with:  streamlit run app.py
# This file = model + pages. How things look (colours, CSS, charts) lives in ui.py.
# Online version of ../app.py: the Viewer runs the model live on the few test patients in data/test,
# the Performance and Dataset pages read the full results from results/ (made by save_results.py).

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

import config
import ui
from data import find_pair_folders, list_pairs, make_lookup
from predict import MIN_PIXELS, device, level_from_percent, load_model

S = config.IMG_SIZE
BATCH = config.BATCH_SIZE
RESIZE = Image.Resampling.BILINEAR      # must match load_image() in data.py, which training uses
PLOT = dict(theme=None, config={"displayModeBar": False})
state = st.session_state


# Part A: connecting the model

@st.cache_resource(show_spinner="Loading the model…")      # load the model ONCE and keep it in memory
def get_model():
    return load_model()


def read_image(source):
    """(image for the model, liver area). The liver is counted exactly like liver_mask() in predict.py."""
    grey = Image.open(source).convert("L")
    return np.array(grey.resize((S, S), RESIZE)), np.array(grey.resize((S, S))) > 0


def read_true_mask(path, lookup):
    m = Image.open(path).convert("L").resize((S, S), Image.Resampling.NEAREST)
    return lookup[np.array(m)]


def run_model(images):
    """(N, H, W) grey images -> (N, H, W) masks, 1 = tumor."""
    model, _ = get_model()
    x = torch.from_numpy(np.asarray(images) / 255.0).float()[:, None].to(device)   # (N, 1, H, W)
    with torch.no_grad():
        return model(x).argmax(1).cpu().numpy()


def dice_score(inter, pred, true):
    return float((2 * inter + 1) / (pred + true + 1))


@st.cache_data
def test_patients():
    """{patient name: [(image path, mask path), ...]}"""
    found = find_pair_folders(config.TEST_DIR)
    pairs = {f.name: list_pairs(i, m) for f, (i, m) in found.items()}
    return dict(sorted(pairs.items(), key=lambda kv: int(kv[0][1:])))


@st.cache_data(persist="disk", show_spinner=False)
def run_patient(name, n_slices, model_version, resize):
    """Run the model on one patient. Saved to disk; redone only when one of the arguments changes."""
    lookup = make_lookup(get_model()[1]["values"])
    pairs = test_patients()[name]
    rows, liver_area = [], np.zeros((S, S), bool)
    for start in range(0, len(pairs), BATCH):
        part = pairs[start:start + BATCH]
        images, livers = zip(*[read_image(i) for i, _ in part])
        for liver, pred, (_, mask_path) in zip(livers, run_model(images), part):
            p, t = pred == 1, read_true_mask(mask_path, lookup) == 1
            rows.append({"liver": int(liver.sum()), "pred": int(p.sum()),
                         "true": int(t.sum()), "inter": int((p & t).sum())})
            liver_area |= liver
    df = pd.DataFrame(rows)
    df["pred_pct"] = df["pred"] / df["liver"].clip(lower=1) * 100
    df["true_pct"] = df["true"] / df["liver"].clip(lower=1) * 100
    return df, ui.square_crop(liver_area)


def patient_slices(name):
    """(table with one row per slice, crop box that fits the liver in every slice)"""
    version = f"{config.MODEL_FILE}-{config.MODEL_FILE.stat().st_mtime}"
    return run_patient(name, len(test_patients()[name]), version, int(RESIZE))


# Online version: only a few test patients and no training images are uploaded. The Performance and
# Dataset pages read the numbers save_results.py saved from the full data, so they show the full results.
RESULTS = config.ROOT / "results"


@st.cache_data
def saved_test_slices():
    """{patient name: table with one row per slice}, for all test patients."""
    df = pd.read_csv(RESULTS / "test_slices.csv")
    return {name: part.reset_index(drop=True) for name, part in df.groupby("patient", sort=False)}


def test_results():
    """One row per patient, plus all slices together."""
    rows, slices = [], []
    for name, df in saved_test_slices().items():
        t = df[["liver", "pred", "true", "inter"]].sum()
        pred_pct, true_pct = t["pred"] / max(t["liver"], 1) * 100, t["true"] / max(t["liver"], 1) * 100
        rows.append({
            "Patient": name, "Slices": len(df), "Dice": dice_score(t["inter"], t["pred"], t["true"]),
            "True tumor %": float(true_pct), "Predicted tumor %": float(pred_pct),
            "True level": level_from_percent(true_pct, t["true"]),
            "Predicted level": level_from_percent(pred_pct, t["pred"]),
            "Has tumor": bool(t["true"] > 0), "Flagged": int((df["pred"] >= MIN_PIXELS).sum()),
        })
        slices.append(df[["liver", "pred", "true", "inter"]])
    return pd.DataFrame(rows), pd.concat(slices)


@st.cache_data
def dataset_stats():
    """Tumor share of every training and validation mask."""
    return pd.read_csv(RESULTS / "dataset_stats.csv")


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


def go_to_slice(i):
    state.slice = int(i)


def open_largest():
    """Start every patient where there is something to see."""
    df, _ = patient_slices(state.patient)
    state.slice = int(np.argmax(df["true"] if df["true"].any() else df["pred"]))


def chart_clicked():
    points = state.slice_map.selection.points
    if points:
        state.slice = int(points[0]["x"])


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


def test_patient_view(controls):
    patients = test_patients()
    state.setdefault("patient", next(iter(patients)))
    with controls:
        name = st.selectbox("Patient", list(patients), key="patient", width=210,
                            format_func=lambda n: f"{n} ({len(patients[n])} slices)", persist_state="session")

    with st.spinner(f"Running the model on all {len(patients[name])} slices of {name}…"):
        df, box = patient_slices(name)
    if state.get("slice_owner") != name:      # another patient was picked: the old slice number means nothing here
        open_largest()
        state.slice_owner = name
    i, last = state.slice, len(df) - 1

    img_path, mask_path = patients[name][i]
    img, liver = read_image(img_path)
    pred = run_model([img])[0]
    true = read_true_mask(mask_path, make_lookup(get_model()[1]["values"]))

    scans, side = st.columns([3.4, 1], gap="large")
    with scans:
        title = f"<span>{name}, slice {i}</span>"
        show_plain_masks(title, img, box, pred, true)
        colour = colour_section()
        if colour.open:
            with colour:
                view = st.segmented_control("View", ["Side by side", "Overlay"], default="Side by side", required=True,
                                            key="view", persist_state="session")
                if view == "Overlay":
                    legend = ui.key("Model", ui.MODEL) + ui.key("Doctor (outline)", ui.DOCTOR_ON_BLACK, filled=False)
                    ui.stage([(title + legend, "CT slice with the model and doctor masks on top of each other",
                               ui.paint(img, box, [(pred, ui.MODEL_RGB, 0.4), (true, ui.DOCTOR_RGB, 0)]))])
                else:
                    show_masks(title, img, box, pred, true)

        with st.container(horizontal=True, vertical_alignment="center"):
            st.html("<h2>Tumor share in each slice</h2>", width="stretch")
            st.button("Largest tumor", on_click=open_largest, help="The slice with the most tumor pixels")
            mismatch = df["pred"] + df["true"] - 2 * df["inter"]        # pixels marked by only one of the two
            st.button("Biggest disagreement", on_click=go_to_slice, args=(mismatch.idxmax(),),
                      help="The slice where the most pixels are marked by only one of the two")
            st.button("Previous", shortcut="A", on_click=go_to_slice, args=(i - 1,), disabled=i == 0)
            st.button("Next", shortcut="D", on_click=go_to_slice, args=(i + 1,), disabled=i == last)
        st.plotly_chart(ui.slice_chart(df, i), key="slice_map", on_select=chart_clicked,
                        selection_mode="points", **PLOT)
        st.slider("Slice", 0, last, key="slice", label_visibility="collapsed", persist_state="session")

    with side:
        p, t = pred == 1, true == 1
        show_findings("This slice", liver.sum(), p.sum(), t.sum(), (p & t).sum())
        total = df.sum()
        show_findings(f"All {len(df)} slices",
                      total["liver"], total["pred"], total["true"], total["inter"])

    show_comparison([("This slice", 1, liver.sum(), p.sum(), t.sum(), (p & t).sum()),
                     (f"All {len(df)} slices", len(df), total["liver"], total["pred"], total["true"], total["inter"])])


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
    top = st.container(horizontal=True, vertical_alignment="bottom")
    with top:
        with st.container(width="stretch", key="viewer_title"):
            ui.heading("Scan viewer", "Where the model finds tumor, next to what the doctor marked.")
        source = st.segmented_control("Scan", ["Test patients", "Upload"], default="Test patients", required=True,
                                      key="source", persist_state="session")
    if source == "Upload":
        upload_view()
    else:
        test_patient_view(top)
    st.html('<p class="note">Model file: '
            f'{config.MODEL_FILE.relative_to(config.ROOT).as_posix()}. Student research project. Not for diagnosis.</p>')


# Part C: Performance, Dataset and About pages

def open_patient(chart):
    """Clicking a patient in a chart opens it in the viewer."""
    points = state[chart].selection.points
    if points and points[0].get("customdata"):
        if points[0]["customdata"][0] in test_patients():      # only a few patients' scans are online
            state.patient = points[0]["customdata"][0]
            state.open_viewer = True
        else:
            st.toast(f"The scans of {points[0]['customdata'][0]} are not online. "
                     f"Patients you can open: {', '.join(test_patients())}.")


def performance_page():
    if state.pop("open_viewer", False):
        st.switch_page(VIEWER)
    pdf, sdf = test_results()
    ui.heading("Model performance",
               f"Measured on {len(pdf)} test patients ({len(sdf):,} slices) against the doctor's masks.")

    has, pred = sdf["true"] > 0, sdf["pred"] >= MIN_PIXELS
    tp, tn = (has & pred).sum(), (~has & ~pred).sum()
    fp, fn = (~has & pred).sum(), (has & ~pred).sum()
    total = sdf.sum()
    match = (pdf["True level"] == pdf["Predicted level"]).sum()
    ui.stats([
        (f"{dice_score(total['inter'], total['pred'], total['true']):.3f}", "Overall Dice",
         "Pixel overlap with the doctor. 1 is perfect."),
        (f"{tp / max(tp + fn, 1):.1%}", "Sensitivity", f"Found {tp:,} of {tp + fn:,} slices with tumor."),
        (f"{tn / max(tn + fp, 1):.1%}", "Specificity", f"Cleared {tn:,} of {tn + fp:,} slices without tumor."),
        (f"{match / len(pdf):.1%}", "Level accuracy", f"Right level for {match} of {len(pdf)} patients."),
    ])

    sick, clear = pdf[pdf["Has tumor"]], pdf[~pdf["Has tumor"]]
    left, right = st.columns(2, gap="large")
    with left:
        st.html(f'<h2>Overlap for each patient</h2><p class="lead">The {len(sick)} patients with a tumor. '
                'Click one to open its scans.</p>')
        st.plotly_chart(ui.dice_chart(sick), key="dice_chart", on_select=lambda: open_patient("dice_chart"),
                        selection_mode="points", **PLOT)
    with right:
        st.html('<h2>Tumor share: model against doctor</h2><p class="lead">Below the diagonal, the model finds '
                'too little. Grid lines mark the level limits.</p>')
        st.plotly_chart(ui.burden_chart(pdf, 24 * len(sick) + 50), key="burden_chart",
                        on_select=lambda: open_patient("burden_chart"), selection_mode="points", **PLOT)

    left, right = st.columns(2, gap="large")
    with left:
        def cell(n, text):
            return f'<td><span class="big">{n:,}</span><small>{text}</small></td>'
        st.html('<h2>Slice by slice</h2><p class="lead">How often the model and the doctor agree that a slice '
                'has a tumor.</p><table class="tbl"><tr><th></th><th>Model: tumor</th><th>Model: clear</th></tr>'
                f'<tr><th>Doctor: tumor</th>{cell(tp, "found")}{cell(fn, "missed")}</tr>'
                f'<tr><th>Doctor: clear</th>{cell(fp, "false alarms")}{cell(tn, "correctly clear")}</tr></table>')
    if len(clear):
        rows = "".join(f'<tr><td>{r["Patient"]}</td><td class="n">{r["Flagged"]} of {r["Slices"]}</td>'
                       f'<td class="n">{r["Predicted tumor %"]:.2f}%</td></tr>' for _, r in clear.iterrows())
        right.html('<h2>Patients without a tumor</h2><p class="lead">Dice can\'t score these, so false alarms are '
                   'counted instead.</p><table class="tbl"><tr><th>Patient</th><th class="n">Slices wrongly flagged'
                   f'</th><th class="n">Liver wrongly marked</th></tr>{rows}</table>')

    st.html("<h2>All patients</h2>")
    table = pdf.drop(columns=["Has tumor", "Flagged"]).assign(Dice=pdf["Dice"].where(pdf["Has tumor"]))
    percent = st.column_config.NumberColumn(format="%.2f%%")
    st.dataframe(table, hide_index=True, height="content", placeholder="–", column_config={
        "Dice": st.column_config.NumberColumn(format="%.3f", help="Empty for patients without a tumor"),
        "True tumor %": percent, "Predicted tumor %": percent})


def curves_page():
    ui.heading("Training curves", "How the model improved over 200 epochs of training on Kaggle.")
    ui.stats([
        ("200", "Epochs", "The app uses the model from epoch 181, the best one on validation."),
        ("0.9340", "Train Dice", "At epoch 181."),
        ("0.9258", "Validation Dice", "At epoch 181, the highest of all epochs."),
        ("0.7708", "Overall test Dice", "On 26 test patients. See Performance."),
    ])
    st.image(str(config.ROOT / "images" / "training_curves.png"), width="stretch",
             caption="Blue is training, orange is validation. The learning rate was halved 7 times, first at epoch 94.",
             alt="Six line charts over 200 epochs: loss falls, while Dice, IoU, pixel accuracy and recall rise "
                 "and level off; the learning rate drops in seven steps")


def dataset_page():
    ui.heading("Dataset", "CT slices where everything except the liver is black, each with a tumor mask.")
    df = dataset_stats()
    tests = saved_test_slices()
    has = df["Tumor %"] > 0
    ui.stats([
        (f"{(df['Split'] == 'Training').sum():,}", "Training slices", "Used to teach the model."),
        (f"{(df['Split'] == 'Validation').sum():,}", "Validation slices", "Used to check the model during training."),
        (f"{sum(map(len, tests.values())):,}", "Test slices", f"From {len(tests)} patients. See Performance."),
        (f"{has.mean():.0%}", "Contain tumor", "Share of training and validation slices."),
    ])
    left, right = st.columns(2, gap="large")
    with left:
        st.html("<h2>Slices with and without tumor</h2>")
        st.plotly_chart(ui.split_chart(list((has.groupby(df["Split"]).mean() * 100).items())), **PLOT)
    with right:
        st.html("<h2>How big the tumors are</h2>")
        st.plotly_chart(ui.size_chart(df.loc[has, "Tumor %"]), **PLOT)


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
- **Epochs:** {200 if config.MODEL_FILE == config.KAGGLE_MODEL else config.EPOCHS}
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
VIEWER = st.Page(viewer_page, title="Viewer", default=True)
st.navigation([VIEWER,
               st.Page(performance_page, title="Performance", url_path="performance"),
               st.Page(curves_page, title="Training curves", url_path="curves"),
               st.Page(dataset_page, title="Dataset", url_path="dataset"),
               st.Page(about_page, title="How it works", url_path="about")], position="top").run()
