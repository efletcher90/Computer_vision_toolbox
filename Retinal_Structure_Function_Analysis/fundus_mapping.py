import xmltodict
import os
import re
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from data_enums_helpers import _to_uint8, _stim_text_hex, _normalise_eye, MP_FOLDER_KEYS, _save_img, QC_DIR, _loci_positions_from_layer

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

    # def calculate_stim_coordinates(self):
    #     for exam in self.exams:
    #         fundus_img = exam['mp_still_path']
    #
    #         with Image.open(fundus_img) as img:
    #             width, height = img.size
    #
    #         scale = width / float(exam['fieldDegreesX'])
    #         # gather grid centre point of current iamge and add the baseline PRL
    #         centre_x = width / 2.0 + float(exam["baselinePRLX_pix"])
    #         centre_y = height / 2.0 + float(exam["baselinePRLY_pix"])
    #
    #         # loop through the stimulus IDs and corresponding intensities and define their x/y pixels based on ray and angle_deg values.
    #         # intensities, ray and angle_deg are stored in stimulus_xx dicts as a list (in that order).
    #         # when calculated, values saved back to dict as list for unpacking/overlaying on png
    #
    #
    #         for stim_keys, stim_vals in exam.items():
    #             # found out that data for stimulus_00 is actually not used and is the measure of the ONH
    #             if not stim_keys.startswith('stimulus_') or stim_keys == "stimulus_00":
    #                 continue
    #
    #             # unpack the three data points from the nested list for each stim_key instance
    #             final_intensity, ray, angle_deg = stim_vals
    #
    #             angle_rad = math.radians(angle_deg)
    #             stim_data.append({
    #                 "stimulus_id": stim_keys,
    #                 "sensitivity_db": -1 if final_intensity > 0 else -final_intensity,
    #                 # had to check online what to do with the radians etc for the coordinate location, will check this is right
    #                 "px_x": centre_x + (ray * math.cos(angle_rad) * scale),
    #                 "px_y": centre_y - (ray * math.cos(angle_rad) * scale),
    #             })
    #
    #         # positions from MAIA's own dots in stim_layer.png (same folder as the stillPicture.png). None if there's no layer
    #         stim_data = []
    #         layer_positions = _loci_positions_from_layer(exam)
    #         if layer_positions:
    #             for stim in stim_data:
    #                 stim['px_x'], stim['px_y'] = layer_positions.get(stim['stimulus_id'], (stim['px_x'], stim['px_y']))
    #             exam['onh_px'] = layer_positions['stimulus_00']
    #
    #         exam['stimuli'] = stim_data
    #
    #     return self.exams

    # using the loci overlay in the MP directory, get the coordinates from the overlay using the helper function
    def calculate_stim_coordinates(self):
        stim_data = []
        for exam in self.exams:
            layer_positions = _loci_positions_from_layer(exam)
            if layer_positions:

                for stim_k, stim_v in exam.items():
                    if not stim_k.startswith('stimulus_') or stim_k == 'stimulus_00':
                        continue
                    final_intensity = stim_v[0]
                    px_x, px_y = layer_positions[stim_k]
                    stim_data.append({'stimulus_id': stim_k,
                                  'sensitivity_db': -1 if final_intensity > 0 else -final_intensity,'px_x': px_x,'px_y': px_y})
                exam['onh_px'] = layer_positions['stimulus_00']
                exam['stimuli'] = stim_data

        return self.exams


class FundusOverlayRenderer:
    def __init__(self, exams, colour_map, mp_dir, output_dir, folder_timestamp, aavb_font):
        self.exams = exams
        self.colour_map = colour_map
        self.mp_dir = mp_dir
        self.output_dir = output_dir
        self.timestamp = folder_timestamp
        self.aavb_font = ImageFont.truetype(aavb_font, 36)

    def draw_mp_data_to_maia_scan(self):
        for patient in self.exams:
            # open the scan image in RGB, assign H and W (these should be 1536x1536 pixels - i.e. typical b-scan dims)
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
            radius = 8

            # gather the calculated pixel and sensitivity info
            for stim in patient.get('stimuli', []):
                px_x = stim["px_x"]
                px_y = stim["px_y"]
                sensitivity = stim["sensitivity_db"]

                # find the matching hex values to the sensitivity, as written in the enum
                # '<0' is a given value, so need to account for that with black
                colour_key = "<0" if sensitivity < 0 else sensitivity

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

                    draw.ellipse([px_x - 14, px_y - 14, px_x + 14, px_y + 14], fill=self.colour_map.get(colour_key), outline="#FFFFFF", width=3)
                    draw.text((px_x, px_y), str(sensitivity), fill=_stim_text_hex(sensitivity), anchor="mm", font_size=22)

                # image identifier and save
                image_name = f"{pair['patient_id']}_{pair['eye']}_{label}_{pair['timepoint']}"
                draw.text((canvas.width - 20, 20), image_name, fill="#FFFFFF", anchor="ra", font=self.aavb_font)

                _save_img(canvas, self.output_dir, os.path.join(QC_DIR, 'registered_mp_oct_overlays'), f"{image_name}_MP_OCT_transformed")
