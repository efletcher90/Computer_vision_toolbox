import csv
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.ndimage import binary_closing, binary_fill_holes, center_of_mass, gaussian_filter, binary_opening, label
import cv2
import os
import math
import numpy as np
import PIL.Image as Image
from matplotlib.colors import ListedColormap
import statsmodels.formula.api as smf

# --- Enums -------- #
# dir for mp and oct data
# PATH_START = r'C:\Users\EdFletcher\OneDrive - AAVantgarde\CARINA'
# OUTPUT_DIR = str(PATH_START/Path(r'Outputs'))

# for dev work, limited input examples
PATH_START = r'C:\Users\EdFletcher\OneDrive - AAVantgarde\CARINA\Dev_data'
OUTPUT_DIR = r"C:\Users\EdFletcher\Downloads\Outputs"

MP_DIR = str(PATH_START/Path(r'Microperimetry_CORC_data'))
OCT_DIR = str(PATH_START/Path(r'OCT_Cleveland_masks'))
EZ_LUT = str(PATH_START/Path(r'EZ_RPE_scalebar_LUT.csv'))
RPE_LUT = str(PATH_START/Path(r'RPE_BM_scalebar_LUT.csv'))

# ---- Fn standardising saving outputs ---
RESULTS_DIR = '01_results'          # LMM and other stats figures for dissemination etc
PER_EYE_DIR = '02_per_eye'          # one bundled figure per eye, visits as rows
PERILESION_DIR = '03_perilesion'    # perilesion plots and analyses
QC_DIR = '04_qc'                    # pipeline checks --- opened when something looks off i.e. grid centres
DATA_DIR = 'csv_data_dumps'                   # csv files of what's been processed
SHOW_PLOTS = False                  # True pauses at each figure for debugging and a looksee

# Saving functions for the figures produced in the pipeline
def _save_fig(fig, run_dir, subfolder, name, show=None):
    save_dir = os.path.join(run_dir, subfolder)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{name}.png")
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")

    if SHOW_PLOTS if show is None else show:
        plt.show()
    plt.close(fig)

    return save_path

# the same as above but for Pillow images (the overlays drawn with ImageDraw)
def _save_img(img, run_dir, subfolder, name):
    save_dir = os.path.join(run_dir, subfolder)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{name}.png")
    img.save(save_path)
    print(f"Saved: {save_path}")

    return save_path

# a list of dicts as dataframes saved to a CSV file
def _save_csv(rows, run_dir, name):
    save_dir = os.path.join(run_dir, DATA_DIR)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{name}.csv")
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f"Saved: {save_path}")

    return save_path

#---
AAVB_FONT = r"C:\Users\EdFletcher\PycharmProjects\Computer_vision_toolbox\Retinal_Structure_Function_Analysis\Supporting_data\PPNeueMachina-PlainRegular.otf"
AAVB_DRKGRN, AAVB_LITGRN = ["#00443E", "#BBFFAF"]

# MP folder keys to match visit
MP_FOLDER_KEYS = {'V1':'Screening', 'V2':'Baseline', 'V3':'Month6', 'V4':'Month12', 'V5':'Month18', 'V6':'Month24'}

# wanted keys to patient metadata stored in 'projection.xml' dict
METADATA_KEYS = ['ExamID', 'ExamBaselineID', 'Age', 'Eye', 'DateTime', 'GridUsed', 'fieldDegreesX', 'fieldDegreesY', 'examPRLX_pix',
                 'examPRLY_pix', 'baselinePRLX_pix', 'baselinePRLY_pix', 'baselineShiftX_pix', 'baselineShiftY_pix',
                  'fixationCenterX', 'fixationCenterY']

# microperimetry db colour values, as shown in PDF files
DB_COLOUR_VALUES = {'<0': '#000000', '0': '#672B8D', '1': '#842577', '2': '#A31E5C', '3': '#C41E40', '4': '#E11E27',
                    '5': '#EE2025', '6': '#EE2125', '7': '#EE2524', '8': '#EF2924', '9': '#EF3024', '10': '#EF3723',
                    '11': '#F04022', '12': '#F04922', '13': '#F05122', '14': '#F15C23', '15': '#F16623',
                    '16': '#F46F23', '17': '#F47722', '18': '#F68D1F', '19': '#FAA21C', '20': '#FEB714',
                    '21': '#FDCC10', '22': '#F3EC0C', '23': '#E4E518', '24': '#D3DE25', '25': '#BCD531',
                    '26': '#A3CD3A', '27': '#8AC53F', '28': '#73BF43', '29': '#59BA46', '30': '#43B648',
                    '31': '#31B349', '32': '#27B24A', '33': '#1DAE4A', '34': '#16A649', '35': '#119C48',
                    '36': '#0E9245'}

# for the OCT still image, get the number of pixels per degree to 1 dp
SLO_PX_PER_DEG = round(float(1536 / 30), 1)

# axis label and slope unit for each predictor the LMM can be fitted on
LMM_PREDICTOR_LABELS = {'ez_thickness_um': ('EZ–RPE thickness (µm)', 'dB/µm'),
                    'rpe_thickness_um': ('RPE–BM thickness (µm)', 'dB/µm'),
                    'dist_deg': ('Distance from lesion border (°)', 'dB/°'),
                    'months': ('Time from baseline (months)', 'dB/month')}

# ------------------ #
# helper functions. These have been separated for Class tidiness
def _to_uint8(img):
    # converts any 16-bit images to 8-bit. 8-bit images are left out
    return (img >> 8).astype(np.uint8) if img.dtype == np.uint16 else img

def _stretch_to_uint8(img, low_pct=1, high_pct=99):
    # map the 1st-99th percentile of brightness onto 0-255 (contrast stretch), clipping the extremes
    # # stretching between the image's own darkest and brightest values uses the full 0–255 range. Should help with
    # difficult SLO scans for registration -- see 20101-15 OD Baseline 4119
    lo, hi = np.percentile(img, (low_pct, high_pct))
    return np.clip((img.astype(float) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

def _clahe(img, clip=2.0):
    # Contrast Limited Adaptive Histogram Equalization
    # Equalises brightness tile by tile (8 x 8 tiles), limited by clip to avoid amplifying noise
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(img)

def _to_gray(img):
    # unless the image has only two dimensions, it creates the image GS
    return img if img.ndim == 2 else img[..., 1]

def _red_cyan(oct_img, mp_img):
    # The fixed slo scan in red and the moving/transforming MP image in cyan
    mp_img = cv2.resize(mp_img, oct_img.shape[::-1])
    return np.dstack([oct_img, mp_img, mp_img])

def _normalise_eye(eye):
    # Standardises either OS/OD or left/right across the datasets/images
    e = str(eye).strip().lower()
    if e in ('left', 'l', 'os'):
        return 'OS'
    if e in ('right', 'r', 'od'):
        return 'OD'
    return e

def _stim_text_hex(d):
    # white text on the dark ellipses is fine, but not so good on the light ones -- this switches the number colour
    stim_hex_value = "#000000" if d > 2 else "#FFFFFF"
    return stim_hex_value

def _rgb_to_thickness(map_img, lut_csv, max_colour_thickness=30):
   # use csv to open the lut_csv corresponding to the thickness:colour mapping from Cleveland
    with open(lut_csv, newline='', encoding='utf-8') as lut_csv:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(lut_csv)]

        # create a dict of key=RGB pixel data as a tuple and value=thickness in microns
        um_rgb_dict = {(int(r['R']), int(r['G']), int(r['B'])): float(r['mean_um']) for r in rows}

        # arrays of the table colours and thicknesses, in the same order, for the nearest colour search
        lut_rgb = np.array(list(um_rgb_dict.keys()), dtype=float)
        lut_um = np.array(list(um_rgb_dict.values()))

        rgb_img = np.array(Image.open(map_img).convert('RGB'))

        # reshape image as a series of 1D pixels. Then align to the closest RGB value in the LUT for that pixel
        # then get the thickness for that pixel
        colours, inverse = np.unique(rgb_img.reshape(-1, 3), axis=0, return_inverse=True)
        distances = np.linalg.norm(colours[:, None, :].astype(float) - lut_rgb[None, :, :], axis=2)
        values = lut_um[distances.argmin(axis=1)]

        # Register any pixel that has a corresponding thickness greater than the max_colour_thickness variable to NaN
        # This way these will not be overlaid onto the final SLO image. We're not interested in any thicknesses that are
        # greater than ~30um... this is the current parameter for the helper fn
        values[distances.min(axis=1) > max_colour_thickness] = np.nan

        # return the map png as well as the thickness map, both as ndarrays --- stored together as a tuple
        return rgb_img, values[inverse.ravel()].reshape(rgb_img.shape[:2])

def _mp_matplotlib_colourmap():
    # slice the dictionary values from the second entry onwards, the black for <0 dB is ignored as required
    colours = list(DB_COLOUR_VALUES.values())[1:]
    mp_cmap = ListedColormap(colours, name='mp_cmap')
    mp_cmap.set_under(DB_COLOUR_VALUES['<0'])

    return mp_cmap

# pixels at or below max_um are removed. Also, NaN = outside the scan, never kept.
# Inner holes, such as those of foveal sparing, are filled in for contouring purposes. Despeckling also occurs for the 'disrupted' ez.
def _clean_mask(thickness, max_um, smooth_sigma_px=0, close_gaps_px=8):
    mask = binary_opening(np.nan_to_num(thickness, nan=999) <= max_um, iterations=3)
    # label takes an array-like object and non-zero values in 'mask' are features and zero values are background
    labels, n_patches = label(mask)

    if n_patches:
        # create 1D array that argmax can select the largest patch from i.e. the lesion or ez disruption
        patch_sizes = np.bincount(labels.ravel())
        # 'label 0' is everything outside the patches and not the main lesion contour/map
        patch_sizes[0] = 0
        mask = labels == patch_sizes.argmax()

    mask = binary_closing(mask, iterations=close_gaps_px)
    mask = binary_fill_holes(mask)

    # add a fine gaussian smoothing filter
    if smooth_sigma_px:
        mask = gaussian_filter(mask.astype(float), sigma=smooth_sigma_px) > 0.5

    return mask

# create a table for csv export. One row per stimulus per visit. The scan's identifiers plus everything stored on that stimulus
def _create_sf_data_table(registered_pairs, scan_keys=('patient_id', 'exam_id', 'eye', 'timepoint')):
    return [{**{k: scan[k] for k in scan_keys}, **stim} for scan in registered_pairs for stim in scan['stimuli']]

def _p_text(p):
    return "(p<0.001)" if p < 0.001 else f"(p={p:.3f})"

def _fit_lmm(df, formula):
    # Ed's stats notes:
    # Repeated measures: each locus (a stimulus position in one eye) is retested at every visit.
    # One eye: random intercept per locus
    # Several eyes: random intercept per eye, locus nested within each eye

    # Generate an eye_id as a combination of patient and eye side. locus is the stim_id of that new eye_id
    df['eye_id'] = df['patient_id'].astype(str) + '_' + df['eye'].astype(str)
    df['locus'] = df['eye_id'] + '_' + df['stimulus_id'].astype(str)
    n_eyes = df['eye_id'].nunique()

    if n_eyes > 1:
        model = smf.mixedlm(formula, df, groups=df['eye_id'], vc_formula={'locus': '0 + C(locus)'})
    else:
        model = smf.mixedlm(formula, df, groups=df['locus'])

    result = model.fit(reml=True)

    print(f"{formula}\nn={len(df)} observations, {n_eyes} eye(s), {df['locus'].nunique()} mp loci")
    print(result.summary())

    return result

# ------- debugging functions ------------------
def _loci_positions_from_layer(exam, dot_radius_px=4):
    layer_path = os.path.join(os.path.dirname(exam['mp_still_path']), 'stim_layer.png')
    if not os.path.exists(layer_path):
        return None
    alpha = np.array(Image.open(layer_path).convert('RGBA'))[..., 3] > 0

    # keep the ~13 px dots, drop the thin number labels (an opening with a disc of radius 5 removes text strokes)
    yy, xx = np.ogrid[-dot_radius_px:dot_radius_px + 1, -dot_radius_px:dot_radius_px + 1]
    dots = binary_opening(alpha, structure=xx ** 2 + yy ** 2 <= dot_radius_px ** 2)
    labels, n_dots = label(dots)
    centres = np.array(center_of_mass(dots, labels, range(1, n_dots + 1)))[:, ::-1]

    # optic nerve (stimulus_00) is the dot furthest from the others, this finds it
    onh_index = np.argmax(np.linalg.norm(centres - np.median(centres, axis=0), axis=1))
    onh_xy, grid_xy = centres[onh_index], np.delete(centres, onh_index, axis=0)

    # the grid is symmetric, so its centre is the mean of its dots
    centre_xy = grid_xy.mean(axis=0)
    scale = alpha.shape[1] / float(exam['fieldDegreesX'])

    # each stimulus's grid position in degrees calculated from its ray and angle - needed help on this one!
    stim_deg = {k: (v[1] * math.cos(math.radians(v[2])), v[1] * math.sin(math.radians(v[2])))
                for k, v in exam.items() if k.startswith('stimulus_') and k != 'stimulus_00'}

    # each dot's grid position in degrees (image y runs down, so flip it), then the stimulus at that grid position
    positions = {}
    for x, y in grid_xy:
        dot_deg = ((x - centre_xy[0]) / scale, -(y - centre_xy[1]) / scale)
        stim_id = min(stim_deg, key=lambda k: math.dist(stim_deg[k], dot_deg))
        positions[stim_id] = (float(x), float(y))

    positions['stimulus_00'] = (float(onh_xy[0]), float(onh_xy[1]))

    # checks: 69 dots, one dot per stimulus, and the optic nerve on the expected side (e.g. left for left eyes)
    onh_left = onh_xy[0] < centre_xy[0]
    eye_left = str(exam['Eye']).strip().lower() in ('left', 'l', 'os')

    print(f"{exam.get('patient_id')} {exam['Eye']} {exam.get('ExamID')}: {n_dots} dots, "
          f"{len(positions) - 1}/{len(stim_deg)} stimuli placed, grid centre ({centre_xy[0]:.0f}, {centre_xy[1]:.0f}), "
          f"optic nerve on the {'left' if onh_left else 'right'}" + ('' if onh_left == eye_left else '  <-- CHECK: unexpected side'))

    return positions

# change the metadata name from the Header to print all in the mp dir. Currently set to the GridUsed
def _print_mp_metadata(data_name=None):
    metadata_count = Counter()
    for dirpath, _, filenames in os.walk(MP_DIR):
        for name in filenames:
            if name.lower() != 'projection.xml':
                continue
            with open(os.path.join(dirpath, name), 'rb') as f:
                header = xmltodict.parse(f.read())['MitProjection']['Header']

            # cahnge the data name if not GridUsed
            data = header.get(data_name)
            metadata_count[data] += 1
            print(f"{data_name} {data:>4} | ExamID {header.get('ExamID'):>5} | {header.get('Eye'):<5} | {dirpath}")

    print(f'\nExams per {data_name}:', dict(metadata_count))

print_mp_metadata()