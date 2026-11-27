import os
from PIL import Image
import csv
import json
from data_enums_helpers import _normalise_eye, _to_gray, _red_cyan, _to_uint8
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.patheffects as pe
import numpy as np
from rtnls_registration import Registration
from rtnls_registration.utils import plot_matches
from operator import itemgetter

class FundusRegistrator:
    def __init__(self, exams, oct_dir, output_dir, aavb_font, folder_timestamp):
        self.oct_dir = oct_dir
        self.output_dir = output_dir
        self.aavb_font = aavb_font
        self.exams = exams
        self.timestamp = folder_timestamp

    # Create list of the SLO tifs during OCT imaging
    def get_oct_list(self):
        oct_list = []

        # find all the scan folders within the root directory then os.walk
        folders = sorted([os.path.join(self.oct_dir, name) for name in os.listdir(self.oct_dir) if os.path.isdir(os.path.join(self.oct_dir, name))])

        for folder in folders:
            for dirpath, _, filenames in os.walk(folder):
                # gather lower case filenames in folder
                filenames = {files.lower(): files for files in filenames}

                fundus_path = ez_rpe_path = rpe_bm_path = slo_name = None

                for file in filenames:
                    if file.endswith('slo.tif'):
                        slo_name = filenames[file]
                        fundus_path = os.path.join(dirpath, slo_name)
                    elif file.endswith('ez_rpe_minus_fluid_map.png'):
                        ez_rpe_path = os.path.join(dirpath, filenames[file])
                    elif file.endswith('rpe_bm_map.png'):
                        rpe_bm_path = os.path.join(dirpath, filenames[file])

                # once every file in the folder has been checked, add an entry if it has an SLO image
                if fundus_path:
                    p_id, exam_visit, eye = slo_name.split('_')[:3]

                    oct_list.append({'slo_path': fundus_path,
                                     'ez_rpe_map_path': ez_rpe_path,
                                     'rpe_bm_map_path': rpe_bm_path,
                                     'patient_id': p_id,
                                     'exam_time': exam_visit,
                                     'eye': eye}
                                    )
        return oct_list

    def match_oct_with_mp(self, oct_scan_imgs):
        oct_mp_pairs = []

        for patient in self.exams:
            # as far as I can see, the MAIA PDFs state that the first Baseline is used as the BL. I'm not sure what the
            # second one is used for... point raised with Dalila
            if patient['timepoint'].lower() == 'baseline' and patient['repeat'] == 1:
                continue

            eye = _normalise_eye(patient['Eye'])
            timepoint = patient['timepoint'].lower()

            matches = [img for img in oct_scan_imgs if img['patient_id'] == patient['patient_id']
                       and img['exam_time'].lower() == timepoint and _normalise_eye(img['eye']) == eye]

            if not matches:
                print(
                    f"{patient['patient_id']}_{patient['ExamID']}: no OCT SLO found for {eye} eye at {patient['timepoint']}")
                continue

            slo = matches[0]
            oct_mp_pairs.append({'patient_id': patient['patient_id'],
                                 'exam_id': patient['ExamID'],
                                 'eye': patient['Eye'],
                                 'timepoint': patient['timepoint'],
                                 'mp_still_path': patient['mp_still_path'],
                                 'stimuli': patient['stimuli'],
                                 'slo_path': slo['slo_path'],
                                 'ez_rpe_map_path': slo['ez_rpe_map_path'],
                                 'rpe_bm_map_path': slo['rpe_bm_map_path']})

        return sorted(oct_mp_pairs, key=itemgetter('patient_id'))

    def mp_oct_fundus_registration(self, mp_oct_pairs, see_reg_matches=False):
        font = FontProperties(fname=self.aavb_font, size=14)
        font_stroke = [pe.withStroke(linewidth=1, foreground='black')]
        registered_pairs = []

        for pair in dict(sorted(mp_oct_pairs)):

            mp_img = Image.open(pair['mp_still_path']).transpose(Image.Transpose.ROTATE_90)
            mp_img = _to_uint8(np.array(mp_img))
            slo_img = _to_uint8(np.array(Image.open(pair['slo_path'])))

            # register MP to OCT SLO using the 'Retinalysis-registration' module - see runner.py call for Github link
            registrator = Registration(max_rotation_deg=10)
            transform = registrator(mp_img, slo_img)

            # number of matched points the registration was based on (0 means it failed)
            n_matches = len(getattr(registrator, 'final_matches', []))
            transform_summary = f'Registration based on {n_matches} matched points' if n_matches else 'Registration FAILED'
            print(f"{pair['exam_id']} {pair['timepoint']}: {transform_summary}")

            # warp the MP image into the SLO'stim pixel frame (same size as the SLO)
            mp_warped = transform.warp(mp_img, slo_img.shape[:2])

            # create a 2 plot figure, showing the before and after registration
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.4))

            ax1.imshow(_red_cyan(_to_gray(slo_img), _to_gray(mp_img)))
            ax1.set_title(f'Before registration', fontproperties=font)
            ax1.axis('off')

            ax2.imshow(_red_cyan(_to_gray(slo_img), _to_gray(mp_warped)))
            ax2.set_title(f'After registration', fontproperties=font)
            ax2.axis('off')

            if see_reg_matches:
                plot_matches(registrator)

            # add AAVBio font and add a stroke to the cyan and red label text
            fig.text(0.99, 0.94, 'MP scan (transformed)', color='#00FFFF', fontproperties=font, ha='right', va='bottom', path_effects=font_stroke)
            fig.text(0.99, 0.91, 'OCT scan (fixed)', color='#FF0000', fontproperties=font, ha='right', va='bottom')

            # print the figure title as well as the scale and rotation values of the mp scan about the centre point of the image
            fig.suptitle(f"Patient: {pair['patient_id']} - MP_Exam_ID: {pair['exam_id']} - {pair['eye']} Eye - {pair['timepoint']}", font=font, fontsize=14)
            fig.text(0.5, 0.02, transform_summary, ha='center', va='bottom', font=font, fontsize=14)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.02)
            plt.show()
#
            transf_coords = transform.apply(np.array([[stim['px_x'], stim['px_y']] for stim in pair['stimuli']]))
            for stim, (t_x, t_y) in zip(pair['stimuli'], transf_coords):
                stim.update({'transf_px_x': float(t_x), 'transf_px_y': float(t_y)})

            # Keep the transform data and the prepared images (i.e. transformed 8-bit MP scan and single channel SLO) for the final overlay
            if n_matches:
                registered_pairs.append({**pair,'transform_data': transform,'mp_img': mp_img,'slo_img': _to_gray(slo_img),'transform_summary': transform_summary})

        # Create a transform data dump csv file, save in output folder
        fields = ['patient_id', 'exam_id', 'eye', 'timepoint', 'transform_summary', 'transform_data']
        csv_path =  os.path.join(self.output_dir, f"transformation_dump_{self.timestamp}.csv")

        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row_pair in registered_pairs:
                row = {k: row_pair[k] for k in fields[:-1]}
                row['transform_data'] = json.dumps(row_pair['transform_data'].to_dict())
                writer.writerow(row)

        return registered_pairs
