"""Run with python3 -m streamlit run crystal_demo_blind.py"""
from time import perf_counter
import hashlib
import random
import re
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

SCALE = 0.5
BACKGROUND_SIGMA = 25
METHOD = dict(coherence=0.30, energy=1.5, open=3, close=5)

def scale_mask():
    mask = np.zeros((1504, 1504), dtype=bool)
    y = 13
    for height, intervals in [(1, [(11, 27)]), (1, [(11, 28)]), (1, [(11, 29)]), (9, [(11, 29), (30, 52)]), (1, [(11, 28), (30, 52)]), (1, [(11, 27), (30, 52), (86, 92)]), (3, [(11, 17), (30, 36), (86, 92)]), (4, [(11, 17), (86, 92)]), (7, [(11, 92)]), (11, [(11, 17), (86, 92)])]:
        for left, right in intervals:
            mask[y:y + height, left:right] = True
        y += height
    return mask

MASK = scale_mask()

IGNORE = cv2.resize(MASK.astype('uint8'), (752, 752), interpolation=cv2.INTER_AREA) > 0

IGNORE = cv2.dilate(IGNORE.astype('uint8'), np.ones((5, 5), np.uint8)).astype(bool)

def remove_scale_bar(g):
    if g.shape != MASK.shape:
        raise ValueError('1504 x 1504 px görüntü gerekli.')
    g = g.copy()
    g[:80, :120] = cv2.inpaint(g[:80, :120], MASK[:80, :120].astype('uint8'), 3, cv2.INPAINT_NS)
    return g

def prepare(g):
    return cv2.resize(remove_scale_bar(g), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)

def structure_tensor(f, sigma):
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sigma) for a in (gx * gx, gy * gy, gx * gy))
    energy = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (energy + 1e-06)
    return (np.clip(coherence, 0, 1), energy / max(float(np.median(energy)), 1e-06))

def segment(coherence, energy, p, ignore=IGNORE, ratio=1):
    binary = ((coherence < p['coherence']) & (energy > p['energy']) & ~ignore).astype('uint8')

    def morph(a, op, size):
        if not size:
            return a.copy()
        k = (size - 1) * ratio + 1
        z = cv2.morphologyEx(a, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        z[ignore] = 0
        return z
    opened = morph(binary, cv2.MORPH_OPEN, p['open'])
    return (binary, opened, morph(opened, cv2.MORPH_CLOSE, p['close']))


DEV = {
    "IMG": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 45, 46, 47, 49, 50, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 201},
    "EXP1": {51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160},
    "EXP2": {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272},
}

CUTOFF = 7882
AUTO = (("Background subtraction", None),)
FILTERS = ["Gaussian blur", "Median filter", "Mean filter", "Histogram equalization",
           "CLAHE", "Background subtraction", "Otsu threshold", "Gaussian + CLAHE"]
TIPS = {
    "Gaussian blur": "Look for softened edges and lost texture in small crystals.",
    "Mean filter": "Averaging can blur the boundaries between neighboring crystals.",
    "Median filter": "Compare isolated bright specks and thin needle tips.",
    "Histogram equalization": "Higher global contrast can make CEX intersections stand out.",
    "CLAHE": "Local contrast can strengthen both crystal edges and background noise.",
    "Background subtraction": "Compare the center and the edges after correcting uneven lighting.",
    "Otsu threshold": "White regions can include both PG and bright CEX needles."
}


def natural(path):
    return [int(v) if v.isdigit() else v.lower() for v in re.split(r"(\d+)", path.name)]


def split_of(path):
    """Return 'dev', 'test' or 'excluded' for a dataset frame, '' if the name is unknown."""
    m = re.fullmatch(r"(IMG|EXP1|EXP2)[ _-]*\(?(\d+)\)?", path.stem.upper())
    if not m:
        return ""
    series, n = m[1], int(m[2])
    if not 1 <= n <= {"IMG":201,"EXP1":177,"EXP2":272}[series]:
        return ""
    if n in DEV[series]:
        return "dev"
    if series == "IMG" and n in (38,44,48):
        return "excluded"
    return "test"


def choose_image():
    mode = st.radio("Image source", ["Dataset", "Upload"], horizontal=True)
    if mode == "Upload":
        file = st.file_uploader("1504 × 1504 raw frame", type=["png","jpg","jpeg","tif","tiff","bmp"])
        if not file:
            st.stop()
        return cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), 0), None, {}, ("upload", file.name)
    project = Path(__file__).resolve().parent
    desktop = Path.home() / "Desktop" / "Crystal_Project"
    if not (project / "raw").is_dir() and (desktop / "raw").is_dir():
        project = desktop
    st.session_state.setdefault("folder_path", str(project))
    with st.expander("Dataset folder", expanded=not (project / "raw").is_dir()):
        folder = Path(st.text_input("Project or raw folder", key="folder_path")).expanduser()
    root = folder if folder.name == "raw" else folder / "raw"
    groups = {}
    for positive, subfolder in [(True,"with_impurity"),(False,"without_impurity")]:
        directory = root / subfolder
        if directory.is_dir():
            files = [p for p in directory.iterdir() if p.suffix.lower()==".png" and not p.name.startswith(".")]
            for path in sorted(files,key=lambda p:(not p.name.upper().startswith("IMG"),natural(p))):
                groups[path] = positive
    if not groups:
        st.info("Select a folder containing raw/with_impurity and raw/without_impurity, or choose Upload.")
        st.stop()
    choices = [p for p in groups if split_of(p) != "excluded"]
    if st.checkbox("Test images only", value=True):
        choices = [p for p in choices if split_of(p) == "test" and
                   (p.stem.upper().startswith("IMG") == groups[p])]
        if not choices:
            st.warning("No test frames found. Uncheck Test images only or select the complete raw folder.")
            st.stop()
    # Anonymous, reproducibly shuffled choices: filenames contain class information.
    random.Random(42).shuffle(choices)
    anonymous_names = {p: f"Frame {i:03d}" for i, p in enumerate(choices, 1)}
    frame = st.selectbox("Image", choices, format_func=anonymous_names.__getitem__)
    return cv2.imread(str(frame),0), groups[frame], groups, ("dataset", str(frame.resolve()))


def preview(a):
    if a.dtype == np.uint8:
        return a
    return cv2.normalize(a,None,0,255,cv2.NORM_MINMAX,dtype=cv2.CV_8U)


def apply_filter(a, name, parameter):
    if name == "Gaussian blur":
        return cv2.GaussianBlur(a,(0,0),parameter)
    if name == "Mean filter":
        return cv2.blur(a,(3,3))
    if name == "Median filter":
        return cv2.medianBlur(a if parameter <= 5 else preview(a), parameter)
    if name == "Background subtraction":
        f = a.astype(np.float32)
        return f - cv2.GaussianBlur(f,(0,0),BACKGROUND_SIGMA)
    # Convert signed background residuals only for operators requiring 8-bit input.
    u = preview(a)
    if name == "CLAHE":
        return cv2.createCLAHE(parameter,(8,8)).apply(u)
    if name == "Histogram equalization":
        return cv2.equalizeHist(u)
    if name == "Otsu threshold":
        return cv2.threshold(u,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
    raise ValueError(name)


def measure(areas):
    detected = areas[areas >= CUTOFF]
    total = int(detected.sum())
    return 100 * total / MASK.size, len(detected), total, int(areas.max(initial=0))


def overlay_image(g, region, candidates=None):
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if candidates is not None:
        small, _ = cv2.findContours(candidates, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, small, -1, (240, 200, 60), 2)
    red = np.full_like(rgb, (255, 35, 22))
    tint = cv2.addWeighted(rgb, 0.68, red, 0.32, 0)
    cv2.copyTo(tint, region, rgb)
    contours, _ = cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (255, 45, 35), 5)
    return rgb


def colormap(a, vmax=1.0):
    """Viridis view of a map scaled from 0 to vmax, as in the paper's figures."""
    u = np.uint8(np.clip(a / vmax, 0, 1) * 255)
    return cv2.cvtColor(cv2.applyColorMap(u, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)


def comparison(area):
    sign = ">" if area > CUTOFF else "=" if area == CUTOFF else "<"
    return f"{area:,} {sign} {CUTOFF:,} px²"


def show_metrics(values):
    coverage, count, total, largest = values
    columns = st.columns(4)
    for col, (name,value) in zip(columns, [
        ("PG area coverage", f"{coverage:.2f}%"),
        ("Detected regions", f"{count:,}"),
        ("Total PG area", f"{total:,} px²"),
        ("Largest candidate area", f"{largest:,} px²"),
    ]):
        col.metric(name, value)
    columns[-1].markdown("**" + comparison(largest) + "**")
    st.caption("Red regions meet the 7,882 px² cutoff. Yellow candidates fall below it. Coverage measures the red mask as a share of the full image, not chemical concentration.")


def step_name(step):
    name, parameter = step
    if name == "Gaussian blur":
        return f"Gaussian (σ={parameter:g})"
    if name == "Median filter":
        return f"Median ({parameter} × {parameter})"
    if name == "CLAHE":
        return f"CLAHE (clip={parameter:g})"
    return name


def process(g,chain,history=None):
    a = prepare(g)
    if history is not None and chain:
        history.append(("Original", a))
    for i,step in enumerate(chain,1):
        a = apply_filter(a,*step)
        if history is not None:
            history.append((f"{i}. {step_name(step)}",a))
    return detect(a)


def detect(a):
    coherence,energy = structure_tensor(a.astype(np.float32),4)
    mask = segment(coherence,energy,METHOD)[2]
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask,connectivity=8)
    areas = stats[:,cv2.CC_STAT_AREA] / SCALE**2
    areas[0] = 0
    return a,coherence,energy,mask,labels,areas


def gallery(panels,roi):
    for col,(title,img) in zip(st.columns(len(panels)),panels):
        with col:
            st.markdown("**"+title+"**")
            if roi:
                x,y,w = roi
                k = img.shape[0]//752
                img = img[y*k:(y+w)*k,x*k:(x+w)*k]
            st.image(img,width="stretch")


def editor():
    chain = st.session_state.setdefault("chain",())
    a,b,c,d = st.columns([4,2,1.4,1.4],vertical_alignment="bottom")
    name = a.selectbox("Next filter",FILTERS)
    combo = name == "Gaussian + CLAHE"
    param = None
    if combo or name == "Gaussian blur":
        param = st.slider("Gaussian sigma (px)",0.5,5.0,1.0,0.5,key="sigma")
    if name == "Median filter":
        param = st.select_slider("Median kernel size",[3,5,7,9],value=3,
                                 format_func=lambda k: f"{k} × {k}")
    if combo or name == "CLAHE":
        clip = st.slider("CLAHE clip limit",0.5,8.0,2.0,0.5,key="clip")
        if not combo:
            param = clip
    if b.button("Add filter",type="primary",width="stretch"):
        if combo:
            chain += (("Gaussian blur",param),("CLAHE",clip))
        else:
            chain += ((name,param),)
    if c.button("Undo",width="stretch"):
        chain = chain[:-1]
    if d.button("Clear",width="stretch"):
        chain = ()
    st.session_state.chain = chain
    st.write(" → ".join(["Original"]+[step_name(step) for step in chain]) if chain else "No filter applied. Select a filter and click Add filter.")
    return chain


def scores(hits,counts):
    accuracy = sum(hits)/sum(counts)
    balanced = (hits[0]/counts[0] + hits[1]/counts[1])/2
    return accuracy,balanced


def sample_paths(groups,full):
    by_series = {k:[] for k in DEV}
    for path,label in groups.items():
        m = re.fullmatch(r"(IMG|EXP1|EXP2)[ _-]*\(?(\d+)\)?",path.stem.upper())
        if m and (m[1]=="IMG")==label and int(m[2]) in DEV[m[1]]:
            by_series[m[1]].append(path)
    rng = random.Random(42)
    for series in by_series.values():
        rng.shuffle(series)
    if full:
        return sum(by_series.values(),[])
    return by_series["IMG"][:10]+by_series["EXP1"][:5]+by_series["EXP2"][:5]


def evaluate(groups,chain):
    with st.expander("Check accuracy on more images"):
        full = st.checkbox("Use all available development images")
        files = sample_paths(groups,full)
        if not files or len(set(groups[p] for p in files))!=2:
            st.caption("This check needs labeled development frames from both classes.")
            return
        st.caption("Development frames only. This check keeps the 7,882 px² cutoff fixed across filters. The study tuned cutoffs per fold, so its cross-validation scores may differ.")
        key = (tuple((str(p),p.stat().st_mtime_ns) for p in files),chain)
        if st.button(f"Measure accuracy on {len(files)} images"):
            bar = st.progress(0)
            hits = [0,0]
            counts = [0,0]
            for i,path in enumerate(files,1):
                try:
                    g = cv2.imread(str(path),0)
                    if g is not None and g.shape==MASK.shape:
                        predicted = process(g,chain)[-1].max() >= CUTOFF
                        counts[int(groups[path])] += 1
                        hits[int(groups[path])] += int(predicted==groups[path])
                except cv2.error:
                    pass
                bar.progress(i/len(files))
            bar.empty()
            st.session_state.measurement = key,hits,counts
        old,hits,counts = st.session_state.get("measurement",(None,0,[0,0]))
        if old==key:
            n = sum(counts)
            if n<len(files):
                st.warning(f"Skipped {len(files)-n} unreadable or incorrectly sized frames.")
            if min(counts):
                accuracy,balanced = scores(hits,counts)
                left,right = st.columns(2)
                left.metric("Accuracy",f"{accuracy:.2%}")
                right.metric("Balanced accuracy",f"{balanced:.2%}")
                st.caption(f"Correct classifications: {sum(hits)}/{n} overall, {hits[1]}/{counts[1]} PG and {hits[0]}/{counts[0]} CEX only. Balanced accuracy gives both classes equal weight.")
            else:
                st.warning("Both classes must have readable frames.")


def main():
    st.set_page_config(page_title="Crystal microscopy",layout="wide")
    st.markdown("<style>.block-container{max-width:1450px;padding-top:3.5rem}h1{letter-spacing:-.03em}</style>",unsafe_allow_html=True)
    with st.sidebar:
        st.subheader("Crystal microscopy")
        page = st.radio("Mode",["Live Detection","Image Processing"],label_visibility="collapsed")
        try:
            g,label,groups,source_key = choose_image()
        except (OSError,cv2.error,ValueError):
            g = None
        if g is None or g.shape!=MASK.shape:
            st.error("Choose a readable 1504 × 1504 raw frame.")
            st.stop()
        roi = None
        if st.toggle("Zoom into the same area"):
            w = st.select_slider("Window size",[96,188,376],value=188)
            x = st.slider("Horizontal position",0,752-w,(752-w)//2)
            y = st.slider("Vertical position",0,752-w,(752-w)//2)
            roi = x,y,w
            st.caption("The decision always covers the full frame.")
    live = page=="Live Detection"
    st.title(page)
    chain = AUTO if live else editor()
    # The detector receives pixels and the filter chain, never the dataset label.
    # Any changed image, mode or filter chain requires a fresh explicit run.
    image_key = hashlib.sha256(g.tobytes()).hexdigest()
    run_key = (page, source_key, image_key, chain)
    if st.session_state.get("active_run_key") != run_key:
        st.session_state.active_run_key = run_key
        st.session_state.pop("detection_result", None)
        st.session_state.pop("reference_revealed", None)

    st.markdown("**Original raw image**")
    original = g
    if roi:
        x,y,w = roi
        original = g[y*2:(y+w)*2,x*2:(x+w)*2]
    st.image(original, width=520)
    if st.button("Detect impurity", type="primary"):
        history = []
        with st.spinner("Analyzing crystal texture..."):
            start = perf_counter()
            result = process(g, chain, None if live else history)
            values = measure(result[-1])
            elapsed = (perf_counter()-start)*1000
        st.session_state.detection_result = (result, values, elapsed, history)
        st.session_state.reference_revealed = False

    saved = st.session_state.get("detection_result")
    if saved is None:
        st.info("Select a raw frame, then click Detect impurity. The reference label is not used for detection.")
        if not live and groups:
            evaluate(groups,chain)
        return

    (f,c,e,mask,labels,areas), values, elapsed, history = saved
    keep = areas>=CUTOFF
    count = int(keep.sum())
    small = (areas>0)&~keep
    region = cv2.resize(keep[labels].astype("uint8"),(1504,1504),interpolation=cv2.INTER_NEAREST)
    candidates = cv2.resize(small[labels].astype("uint8"),(1504,1504),interpolation=cv2.INTER_NEAREST)
    overlay = overlay_image(g,region,candidates)
    decision = "PG detected" if count else "No PG detected"
    if count:
        st.warning(f"**Algorithm prediction: {decision}**")
    else:
        st.success(f"**Algorithm prediction: {decision}**")
    st.caption("Prediction based on image texture and morphology, not chemical identification.")
    if live:
        show_metrics(values)
        left,right = st.columns([1,1.06],gap="large")
        with left:
            gallery([("1 · Background correction",preview(f)),("2 · Coherence",colormap(c))],roi)
            gallery([("3 · Normalized energy",colormap(e,5)),("4 · Cleaned mask",mask*255)],roi)
        with right:
            gallery([("5 · Detection result",overlay)],roi)

        st.caption(f"Pipeline time {elapsed:.1f} ms (preprocessing through area measurement, excluding image loading and rendering) · Previously reported test accuracy: 94.50% on 327 frames (not recalculated here).")
    else:
        gallery([("Filtered image" if chain else "No filter",preview(f)),("Detection result",overlay)],roi)
        show_metrics(values)
        if chain:
            st.write(TIPS[chain[-1][0]])
            with st.expander("Compare filter steps"):
                rows = []
                for name, img in history:
                    coverage,n,total,largest = values if img is f else measure(detect(img)[-1])
                    rows.append({"Processing step": name, "PG coverage": f"{coverage:.2f}%",
                                 "Regions": n, "Area (px²)": total, "Largest vs. cutoff": comparison(largest)})
                st.dataframe(rows,hide_index=True,width="stretch")
                st.caption("Each row includes all preceding filters. Greater coverage alone does not mean better detection.")
                for i in range(0,len(history),4):
                    gallery([(name,preview(img)) for name,img in history[i:i+4]],roi)
        if groups:
            evaluate(groups,chain)

    st.divider()
    if label is None:
        st.caption("Uploaded image: no reference label available.")
    elif st.button("Reveal reference label"):
        st.session_state.reference_revealed = True
    if label is not None and st.session_state.get("reference_revealed", False):
        truth = "PG present" if label else "CEX only"
        correct = bool(count) == label
        show = st.success if correct else st.error
        show(f"Dataset label: {truth} · {'Correct' if correct else 'Incorrect'} image-level prediction")
        st.caption("The dataset label validates presence/absence only, not the exact red-mask location.")



if __name__=="__main__":
    main()
