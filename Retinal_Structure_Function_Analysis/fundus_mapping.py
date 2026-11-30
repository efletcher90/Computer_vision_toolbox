import xmltodict
import os
import re
import math
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from data_enums_helpers import _to_uint8, _stim_text_hex, _normalise_eye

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

                    # get timepoint from the path, e.g. ...\V5-Month18\... is 'Month18'
                    match = re.search(r'_V\d+-([^\\/]+)', dirpath)
                    visit_timepoint = match.group(1) if match else None

                    xml_path = os.path.join(dirpath, filenames['projection.xml'])

                    png_name = filenames.get('stillpicture.png')
                    png_path = os.path.join(dirpath, png_name)

                    mp_data.append({'xml_file':xml_path, 'mp_still_path':png_path, 'timepoint':visit_timepoint, 'patient_id': patient_id})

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

    def calculate_pixel_coordinates(self):
        for patient in self.exams:
            # check and find dims of scan image (these should be 1536x1536 pixels - i.e. typical b-scan dims)
            img_path = patient['mp_still_path']

            with Image.open(img_path) as img:
                width, height = img.size

                # using the fieldDegreesX/Y values from the xml, get the image scale
                scale_x = width / float(patient['fieldDegreesX'])
                scale_y = height / float(patient['fieldDegreesY'])

                # # find grid centre then...
                # # OS images appear to have the grid sitting at the 'baseline PRL' (0,0 for baseline exams).
                # For some reason the OD does not, but this is only for patient 20101-01_OD

                # centre_x, centre_y = width / 2.0, height / 2.0
                # if str(patient['Eye']).strip().lower() in ('left', 'l', 'os'):
                #     centre_x += float(patient["baselinePRLX_pix"])
                #     centre_y += float(patient["baselinePRLY_pix"])

                # grid sits at the baseline PRL (0,0 for baseline exams) -- checked on both patients' OS and OD exams
                centre_x = width / 2.0 + float(patient["baselinePRLX_pix"])
                centre_y = height / 2.0 + float(patient["baselinePRLY_pix"])

            # apply the manual centre offset, if used... seemingly not used in the xml files I have
            centre_x += float(patient["fixationCenterX"]) * scale_x
            centre_y -= float(patient["fixationCenterY"]) * scale_y

            # loop through the stimulus IDs and corresponding intensities and define their x/y pixels based on ray and angle_deg values.
            # intensities, ray and angle_deg are stored in stimulus_xx dicts as a list (in that order).
            # when calculated, values saved back to dict as list for unpacking/overlaying on png

            computed_stim_values = []
            for stim_keys, stim_vals in patient.items():
                if not stim_keys.startswith('stimulus_'):
                    continue

                # found out that data for stimulus_00 is actually not used and is the measure of the ONH
                if stim_keys == "stimulus_00":
                    continue

                # unpack the three data points from the nested list for each stim_key instance
                final_sensitivity, ray, angle_deg = stim_vals

                # MAIA stores thresholds as negative values. Also, a positive value of 1 means not seen
                sensitivity = -1 if final_sensitivity > 0 else -final_sensitivity
                ray = float(ray)
                angle_rad = math.radians(float(angle_deg))

                # had to check online what to do with the radians etc for the coordinate location, will check this is right
                px_x = centre_x + (ray * math.cos(angle_rad) * scale_x)
                px_y = centre_y - (ray * math.sin(angle_rad) * scale_y)

                computed_stim_values.append({
                    "stimulus_id": stim_keys,
                    "sensitivity_db": sensitivity,
                    "px_x": px_x,
                    "px_y": px_y,
                })
            patient['stimuli'] = computed_stim_values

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
        # timestamp the output folder for reconstruction
        save_dir = os.path.join(self.output_dir, f"Untransformed_MP_projections{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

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
            save_path = os.path.join(save_dir, f"{image_name}_untransformed_MP_overlay.png")

            print(f"Saved: {save_path}")
            img.save(save_path)

    def overlay_thickness_maps_to_oct(self, registered_pairs):
        save_dir = os.path.join(self.output_dir, f"OCT_thickness_overlays_{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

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

                save_path = os.path.join(save_dir, f"{image_name}_{label}_thickness_overlay.png")
                img.save(save_path)

                print(f"Saved: {save_path}")

    def overlay_transformed_stim_ellipses_to_oct(self, registered_pairs):
        save_dir = os.path.join(self.output_dir, f"Registered_MP_OCT_overlays_{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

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
                save_path = os.path.join(save_dir, f"{image_name}_MP_OCT_transformed.png")

                canvas.save(save_path)

                print(f"Saved: {save_path}")
