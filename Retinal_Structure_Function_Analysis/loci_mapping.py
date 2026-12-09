import xmltodict
import os
import re
import math
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label, center_of_mass, binary_opening
from scipy.spatial import cKDTree
import numpy as np
from data_enums_helpers import _to_uint8, _stim_text_hex, _normalise_eye, MP_FOLDER_KEYS, _save_img, QC_DIR, GRID_10_2_ROWS_OD

class MicroperimetryParser:
    def __init__(self, mp_dir, metadata_keys):
        self.mp_dir = mp_dir
        self.metadata_keys = metadata_keys

    # Create list of dicts of 'projection.xml' microperimetry datafiles. Also create a set of unique mp exam folders
    def get_mp_list(self):
        mp_data = []
        seen_exams = set()

        # find all the scan folders within the root directory, sorted by visit number (e.g. V1 to V5).
        # each export holds all exams up to that visit, so an exam's own visit is the first folder it appears in
        folders = sorted([os.path.join(self.mp_dir, name) for name in os.listdir(self.mp_dir) if
                          os.path.isdir(os.path.join(self.mp_dir, name))],
                         key=lambda f: int(re.search(r'_V(\d+)', os.path.basename(f)).group(1)))

        # get the patient id from the file basename, just split at the first underscore. This is then assigned to the final dict

        for f in folders:
            patient_id = os.path.basename(f).split("_")[0]
            for dirpath, _, filenames in os.walk(f):
                # gather lower case filenames in folder
                filenames = {files.lower(): files for files in filenames}

                # Due to the nesting of dirs, without filtering out already seen folders, we would duplicate mp data
                # parsing as later visits hold data for previous visits
                if 'projection.xml' in filenames:
                    # Exam folder is named with the ExamID. Skip it if already found in an earlier visit
                    exam_id = os.path.basename(dirpath)
                    if exam_id in seen_exams:
                        continue
                    seen_exams.add(exam_id)

                    # finding the label for the specific visit time
                    labelled = re.findall(r'_V\d+-([A-Za-z][^\\/_]*)', dirpath)
                    numbered = re.findall(r'_(V\d+)', dirpath)
                    visit_timepoint = labelled[-1] if labelled else (
                        MP_FOLDER_KEYS.get(numbered[-1]) if numbered else None)

                    if visit_timepoint is None:
                        print(f"Skipped, no visit label found in: {dirpath}")
                        continue

                    xml_path = os.path.join(dirpath, filenames['projection.xml'])

                    fundus_file = filenames['stillpicture.png']
                    loci_loc_file = filenames['stim_layer.png']
                    png_path = os.path.join(dirpath, fundus_file)
                    loci_path = os.path.join(dirpath, loci_loc_file)
                    mp_data.append({'xml_file':xml_path, 'mp_still_path':png_path, 'loci_loc_path': loci_path, 'timepoint':visit_timepoint, 'patient_id': patient_id})

        return mp_data

    def parse_mp_xml_data(self, xml_files):
        all_xml_data = []

        for mp_file in xml_files:
            xml_path = mp_file['xml_file']
            png_path = mp_file['mp_still_path']
            timepoint = mp_file['timepoint']
            patient_id = mp_file['patient_id']

            xml_dict = {}
            stim_dict = {}

            # read xml as raw bytes (i.e. "rb") then convert to dict w/ xmltodict
            with open(xml_path, "rb") as f:
                raw_bytes = f.read()
                mp_data = xmltodict.parse(raw_bytes, force_list=("Stimulus",))

                # parsing the .xml structure w/ xmltodict module. It creates stim_key=stimulus and stim_value=(final_intensity, ray, angle_deg)
                stimulus_data = mp_data["MitProjection"]["Stimuli"]["Stimulus"]
                for stimulus in stimulus_data:
                    # need to add a zero to stimulus ids lower than 10, so that sorted() works properly
                    stim_key = f"stimulus_{int(stimulus['@id']):02d}"
                    # values are a list of db intensity, ray and angle_deg, in order.
                    # Cartesian positioning used to remap the coordinates from ray and angle_deg - had to seek help here
                    stim_value = [int(stimulus["@final_intensity"]), float(stimulus["@ray"]), float(stimulus["@angle_deg"])]
                    stim_dict[stim_key] = stim_value

            m_data = mp_data["MitProjection"]["Header"]

            # need to filter out any failed scans that have less than the 68 used in the microperimetry SOP
            n_stimuli = len([key for key in stim_dict if key != 'stimulus_00'])
            if n_stimuli < 68:
                continue

            sorted_stim_dict = dict(sorted(stim_dict.items()))

            # add patient metadata k:v pairs to xml_dict
            xml_dict.update({'patient_id':patient_id, 'mp_still_path':png_path, 'timepoint':timepoint})
            xml_dict.update({k: m_data[k] for k in self.metadata_keys if k in m_data})

            # get the OS and OD version of left and right eye, for continuity
            xml_dict['Eye'] = _normalise_eye(xml_dict['Eye'])

            # the sorted stim data is added after the patient metadata so that the original order of the enum list is kept at the start of the dict
            xml_dict.update(sorted_stim_dict)
            all_xml_data.append(xml_dict)

        return all_xml_data

class MicroperimetryCoordinateCalculator:
    def __init__(self, exams):
        self.exams = exams

    def calculate_stim_coordinates(self, dot_radius_px=5):
        for exam in self.exams:
            layer_path = os.path.join(os.path.dirname(exam['mp_still_path']), 'stim_layer.png')
            if not os.path.exists(layer_path):
                continue
                Print(f"layer_path {layer_path} doesn't exist")

            alpha = np.array(Image.open(layer_path).convert('RGBA'))[..., 3] > 0

            # for the mp overlay, keep the ~13 px dots and drop the thin sens number labels
            yy, xx = np.ogrid[-dot_radius_px:dot_radius_px + 1, -dot_radius_px:dot_radius_px + 1]
            dots = binary_opening(alpha, structure=xx ** 2 + yy ** 2 <= dot_radius_px ** 2)
            labels, n_dots = label(dots)
            centres = np.array(center_of_mass(dots, labels, range(1, n_dots + 1)))[:, ::-1]

            # optic nerve (stimulus_00) is the dot furthest from the others, this finds it
            onh_index = np.argmax(np.linalg.norm(centres - np.median(centres, axis=0), axis=1))
            onh_xy, grid_xy = centres[onh_index], np.delete(centres, onh_index, axis=0)
            centre_xy = grid_xy.mean(axis=0)

            # Decide which eye the layout is from using the the optic nerve's laterality (i.e.right of the centre point = right eye, vice versa). Checked against the XML
            right_eye = onh_xy[0] > centre_xy[0]
            xml_right = str(exam['Eye']).strip().lower() in ('right', 'r', 'od')

            # needed some AI help here for the tilt, arb levelling of the rows etc.

            # the grid's tilt, measured from the layout's dots
            # the median angle of every pair of neighbouring dots that sit side by side  ~2° apart
            half_spacing_px = alpha.shape[1] / float(exam['fieldDegreesX'])
            dist, nbr = cKDTree(grid_xy).query(grid_xy, k=5)
            tilts = [math.atan2(v[1], v[0]) for i in range(len(grid_xy)) for d, k in zip(dist[i, 1:], nbr[i, 1:])
                     for v in [grid_xy[k] - grid_xy[i]] if
                     1.6 * half_spacing_px < d < 2.4 * half_spacing_px and v[0] > 0 and abs(v[1]) < 0.4 * v[0]]
            rot = float(np.median(tilts)) if tilts else 0.0

            # undo the grid's tilt so the rows are level, working with y pointing up
            dx, dy = grid_xy[:, 0] - centre_xy[0], -(grid_xy[:, 1] - centre_xy[1])
            level_x, level_y = dx * math.cos(rot) - dy * math.sin(rot), dx * math.sin(rot) + dy * math.cos(rot)

            # group the dots into rows (top first) -- a new row starts wherever the height drops by more than half the spacing
            order = np.argsort(-level_y)
            rows, current = [], [order[0]]
            for prev, i in zip(order[:-1], order[1:]):
                if level_y[prev] - level_y[i] > half_spacing_px:
                    rows.append(current)
                    current = []
                current.append(i)
            rows.append(current)

            # the rows must match the 10-2 shape (2, 6, 8, 8, 10, 10, 8, 8, 6, 2)
            shape = [len(r) for r in rows]
            expected = [len(r) for r in GRID_10_2_ROWS_OD]
            if shape != expected:
                print(
                    f"{exam.get('patient_id')} {exam['Eye']} {exam.get('ExamID')}: {n_dots} dots, rows {shape}, tilt {math.degrees(rot):+.1f}° -- "
                    f"not the 10-2 shape {expected}  <-- CHECK")
                continue

            # read each row left to right and give out the IDs (right eye as listed, left eye each row reversed)
            layer_positions = {}
            for row, ids in zip(rows, GRID_10_2_ROWS_OD):
                row = sorted(row, key=lambda i: level_x[i])
                for i, stim_num in zip(row, ids if right_eye else ids[::-1]):
                    layer_positions[f'stimulus_{stim_num:02d}'] = (float(grid_xy[i, 0]), float(grid_xy[i, 1]))

            print(f"{exam.get('patient_id')} {exam['Eye']} {exam.get('ExamID')}: {n_dots} dots, 68/68 placed by row, "
                f"tilt {math.degrees(rot):+.1f}°, optic nerve on the {'right' if right_eye else 'left'}" + (
                    '' if right_eye == xml_right else '  <-- CHECK: XML says the other eye'))

            stim_data = []
            for stim_k, stim_v in exam.items():
                if not stim_k.startswith('stimulus_') or stim_k == 'stimulus_00':
                    continue

                final_intensity = stim_v[0]
                px_x, px_y = layer_positions[stim_k]
                stim_data.append({'stimulus_id': stim_k,
                                  'sensitivity_db': -1 if final_intensity > 0 else -final_intensity,
                                  'px_x': px_x,
                                  'px_y': px_y})

            exam['onh_px'] = (float(onh_xy[0]), float(onh_xy[1]))
            exam['stimuli'] = stim_data

        return self.exams

class FundusOverlayRenderer:
    def __init__(self, exams, colour_map, mp_dir, output_dir, folder_timestamp, aavb_font, locus_rad_on_slo):
        self.exams = exams
        self.colour_map = colour_map
        self.mp_dir = mp_dir
        self.output_dir = output_dir
        self.timestamp = folder_timestamp
        self.aavb_font = ImageFont.truetype(aavb_font, 36)
        self.locus_rad_on_slo = locus_rad_on_slo

    def draw_mp_data_to_maia_scan(self):
        for patient in self.exams:

            img_path = patient['mp_still_path']
            img = Image.open(img_path)
            arr = np.array(img, dtype=np.uint16)
            arr= _to_uint8(arr)
            img = Image.fromarray(arr)

            # make sure that the canvas is RGB, otherwise the circles won't be colour coded
            img = img.convert("RGB")

            # rotate image based on previously written left/right eye
            img = img.transpose(Image.Transpose.ROTATE_90)

            draw = ImageDraw.Draw(img)
            # get the radius - Goldmann III stimulus diameter = 0.43deg, so radius is 0.215
            # the image scale in pixels is then grabbed from img width (i.e. 1024) divided by the
            radius = (0.43 / 2) * (img.width / float(patient['fieldDegreesX']))

            # gather the calculated pixel and sensitivity info
            for stim in patient.get('stimuli', []):
                px_x = stim["px_x"]
                px_y = stim["px_y"]
                sensitivity = stim["sensitivity_db"]

                # find the matching hex values to the sensitivity, as written in the enum
                # '<0' is a given value, so need to account for that with black
                colour_key = "<0" if sensitivity < 0 else str(sensitivity)

                # draw the circles for the sensitivity values, adding the corresponding colour map
                draw.ellipse([px_x - radius, px_y - radius, px_x + radius, px_y + radius],
                             fill=self.colour_map.get(colour_key),
                             outline="#FFFFFF",
                             width=1,
                             )
                draw.text((px_x, px_y), str(sensitivity), fill=_stim_text_hex(sensitivity), anchor="mm")

            p_id = patient.get("patient_id")
            exam_id = patient.get("ExamID")
            eye = patient.get("Eye")

            # add image identifier and save in output directory
            image_name = f"{p_id}_{exam_id}_{eye}"
            draw.text((1004, 20), image_name, fill="#FFFFFF", anchor="ra", font=self.aavb_font)

            _save_img(img, self.output_dir, os.path.join(QC_DIR, 'untransformed_mp_overlays'),f"{image_name}_untransformed_MP_overlay")

    def overlay_thickness_maps_to_oct(self, registered_pairs):
        for pair in registered_pairs:
            image_name = f"{pair['patient_id']}_{pair['exam_id']}_{pair['eye']}_{pair['timepoint']}"

            # one overlay per map: EZ-RPE map on the SLO and RPE-BM map on the SLO
            outputs = {'EZ_RPE': pair.get('ez_rpe_map_thickness_overlay'),'RPE_BM': pair.get('rpe_bm_map_thickness_overlay')}

            # keep the two map composites for overlay_stim_ellipses_to_oct
            pair['thickness_map_overlays'] = {label: img for label, img in outputs.items() if img is not None}

            for label, img in pair['thickness_map_overlays'].items():
                # copy so the stored overlay stays clean for the stimulus overlay step
                img = img.copy()
                ImageDraw.Draw(img).text((img.width - 20, 20), f"{image_name} - {label} 0-30um", fill="#FFFFFF", anchor="ra", font=self.aavb_font)

                _save_img(img, self.output_dir, os.path.join(QC_DIR, 'thickness_overlays'),f"{image_name}_{label}_thickness_overlay")

    def overlay_transformed_stim_ellipses_to_oct(self, registered_pairs):
        for pair in registered_pairs:
            stims = pair['stimuli']

            # draw on each thickness map composite, found in the pair>thickness_map_overlays
            for label, canvas in pair.get('thickness_map_overlays', {}).items():
                draw = ImageDraw.Draw(canvas)

                # draw the transformed stimuli, colour coded by stim sensitivity
                for stim in stims:
                    px_x, px_y  = stim['transf_px_x'], stim['transf_px_y']
                    sensitivity = stim['sensitivity_db']
                    colour_key = "<0" if sensitivity < 0 else str(sensitivity)
                    rad = self.locus_rad_on_slo * canvas.width / 1536

                    draw.ellipse([px_x - rad, px_y - rad, px_x + rad, px_y + rad], fill=self.colour_map.get(colour_key), outline="#FFFFFF", width=1)
                    draw.text((px_x, px_y), colour_key, fill=_stim_text_hex(sensitivity), anchor="mm", font_size=12)

                # image identifier and save
                image_name = f"{pair['patient_id']}_{pair['eye']}_{label}_{pair['timepoint']}"
                draw.text((canvas.width - 20, 20), image_name, fill="#FFFFFF", anchor="ra", font=self.aavb_font)

                _save_img(canvas, self.output_dir, os.path.join(QC_DIR, 'registered_mp_oct_overlays'), f"{image_name}_MP_OCT_transformed")
