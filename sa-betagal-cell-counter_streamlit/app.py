
import io
import base64
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from pathlib import Path
from skimage.segmentation import watershed
from skimage.measure import regionprops
from scipy import ndimage as ndi

st.set_page_config(page_title="SA-β-gal Cell Counter", layout="wide")

st.title("SA-β-gal (Blue) Cell Counter")
st.write("Upload brightfield images with SA-β-gal staining to count total cells, SA-β-gal positive (blue) cells, and normal cells.")

# ----- Sidebar: Tunable parameters -----
st.sidebar.header("Tunable Parameters")
use_clahe = st.sidebar.checkbox("Use CLAHE (contrast enhancement)", value=True)
blur_kernel = st.sidebar.number_input("Median blur kernel (odd integer ≥3)", min_value=0, max_value=21, value=3, step=2)

min_cell_area = st.sidebar.number_input("Min cell area (pixels)", min_value=0, max_value=500000, value=150, step=10)
max_cell_area = st.sidebar.number_input("Max cell area (pixels)", min_value=1000, max_value=2000000, value=200000, step=1000)

st.sidebar.markdown("**Blue detection (HSV + LAB)**")
h_lower = st.sidebar.slider("Hue lower (0-179)", 0, 179, 90)
h_upper = st.sidebar.slider("Hue upper (0-179)", 0, 179, 140)
s_lower = st.sidebar.slider("Sat lower (0-255)", 0, 255, 40)
v_lower = st.sidebar.slider("Val lower (0-255)", 0, 255, 20)
lab_b_threshold = st.sidebar.slider("LAB b-channel threshold (0=bluest, 255=yellow)", 0, 255, 135)
blue_logic = st.sidebar.selectbox("Combine HSV & LAB with", ["OR", "AND"])

st.sidebar.markdown("**Cell mask (adaptive threshold)**")
adaptive_block_size = st.sidebar.number_input("Adaptive block size (odd)", min_value=3, max_value=501, value=51, step=2)
adaptive_C = st.sidebar.number_input("Adaptive C (bias)", min_value=-50, max_value=50, value=-5, step=1)
closing_radius = st.sidebar.slider("Morph. closing radius", 0, 20, 3)
opening_radius = st.sidebar.slider("Morph. opening radius", 0, 20, 2)

st.sidebar.markdown("**Watershed separation**")
distance_sigma = st.sidebar.slider("Distance blur sigma", 0.0, 5.0, 1.5, 0.1)
dist_thresh = st.sidebar.slider("Foreground distance threshold (0-1)", 0.0, 1.0, 0.35, 0.01)

blue_fraction_threshold = st.sidebar.slider("Blue fraction threshold per cell", 0.0, 1.0, 0.15, 0.01)

def median_blur_if_needed(img, k):
    if k is not None and int(k) >= 3 and int(k) % 2 == 1:
        return cv2.medianBlur(img, int(k))
    return img

def build_blue_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    lower = np.array([h_lower, s_lower, v_lower], dtype=np.uint8)
    upper = np.array([h_upper, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower, upper)

    b_chan = lab[:, :, 2]
    mask_lab = (b_chan < lab_b_threshold).astype(np.uint8) * 255

    if blue_logic == "AND":
        mask_blue = cv2.bitwise_and(mask_hsv, mask_lab)
    else:
        mask_blue = cv2.bitwise_or(mask_hsv, mask_lab)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask_blue

def adaptive_cell_mask(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        L = clahe.apply(L)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]

    L_norm = cv2.normalize(L, None, 0, 255, cv2.NORM_MINMAX)
    S_norm = cv2.normalize(S, None, 0, 255, cv2.NORM_MINMAX)
    combo = cv2.addWeighted(255 - L_norm, 0.6, S_norm, 0.6, 0)

    block = adaptive_block_size if adaptive_block_size % 2 == 1 else adaptive_block_size + 1
    th = cv2.adaptiveThreshold(combo, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, int(block), int(adaptive_C))

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_radius*2+1, closing_radius*2+1))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening_radius*2+1, opening_radius*2+1))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, close_k, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, open_k, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    cleaned = np.zeros_like(th)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_cell_area <= area <= max_cell_area:
            cleaned[labels == i] = 255
    return cleaned

def watershed_cells(cell_mask, dist_thresh=0.35, sigma=1.5):
    smooth = cv2.GaussianBlur(cell_mask, (0,0), sigma)
    smooth = (smooth > 127).astype(np.uint8)
    dist = cv2.distanceTransform(smooth, cv2.DIST_L2, 3)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    fg = (dist_norm > dist_thresh).astype(np.uint8)
    markers, _ = ndi.label(fg)
    elevation = (1.0 - dist_norm)
    labels_ws = watershed(elevation, markers=markers, mask=smooth)
    return labels_ws

def classify_cells(labels_ws, blue_mask):
    props = regionprops(labels_ws)
    blue_mask_bool = blue_mask.astype(bool)
    classes = {}
    for p in props:
        area = p.area
        if area < min_cell_area or area > max_cell_area:
            continue
        coords = p.coords
        blue_pix = np.count_nonzero(blue_mask_bool[coords[:,0], coords[:,1]])
        blue_frac = blue_pix / max(area, 1)
        is_blue = blue_frac >= blue_fraction_threshold
        classes[p.label] = {
            "is_blue": is_blue,
            "blue_frac": float(blue_frac),
            "area": int(area),
            "centroid_r": float(p.centroid[0]),
            "centroid_c": float(p.centroid[1])
        }
    return classes

def draw_overlay(bgr, labels_ws, classes):
    overlay = bgr.copy()
    unique_labels = np.unique(labels_ws)
    for lab_id in unique_labels:
        if lab_id == 0:
            continue
        mask = (labels_ws == lab_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if lab_id in classes:
            color = (255,0,0) if classes[lab_id]["is_blue"] else (0,255,0)  # BGR
        else:
            color = (0,255,255)  # ignored region (area filter)
        cv2.drawContours(overlay, contours, -1, color, 2)
    total = sum(1 for v in classes.values())
    blue = sum(1 for v in classes.values() if v["is_blue"])
    normal = total - blue
    text = f"Total: {total}  Blue+: {blue}  Normal: {normal}"
    cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 1, cv2.LINE_AA)
    return overlay, total, blue, normal

uploaded_files = st.file_uploader("Upload one or more images", type=["png","jpg","jpeg","tif","tiff","bmp"], accept_multiple_files=True)

if uploaded_files:
    all_rows = []
    cols = st.columns(2)
    for i, up in enumerate(uploaded_files):
        file_bytes = np.frombuffer(up.read(), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            st.error(f"Could not read {up.name}. Skipping.")
            continue

        bgr = median_blur_if_needed(bgr, int(blur_kernel))
        blue_mask = build_blue_mask(bgr)
        cell_mask = adaptive_cell_mask(bgr)
        labels_ws = watershed_cells(cell_mask, dist_thresh=dist_thresh, sigma=distance_sigma)
        classes = classify_cells(labels_ws, blue_mask)
        overlay, total, blue, normal = draw_overlay(bgr, labels_ws, classes)

        # Show results
        with cols[i % 2]:
            st.subheader(up.name)
            st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption=f"Total={total}, Blue+={blue}, Normal={normal}", use_column_width=True)
            st.download_button(
                label="Download overlay PNG",
                data=cv2.imencode(".png", overlay)[1].tobytes(),
                file_name=f"{Path(up.name).stem}_overlay.png",
                mime="image/png"
            )
            st.download_button(
                label="Download blue mask PNG",
                data=cv2.imencode(".png", blue_mask)[1].tobytes(),
                file_name=f"{Path(up.name).stem}_blue.png",
                mime="image/png"
            )
            st.download_button(
                label="Download cell mask PNG",
                data=cv2.imencode(".png", cell_mask)[1].tobytes(),
                file_name=f"{Path(up.name).stem}_cells.png",
                mime="image/png"
            )

        all_rows.append({
            "image": up.name,
            "total_cells": int(total),
            "blue_cells": int(blue),
            "normal_cells": int(normal),
            "blue_fraction": float(blue / total if total > 0 else 0.0)
        })

    df = pd.DataFrame(all_rows)
    st.markdown("### Summary Table")
    st.dataframe(df, use_container_width=True)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results.csv", data=csv, file_name="results.csv", mime="text/csv")

else:
    st.info("Upload images to start.")
