import os
from PIL import Image
import csv
import json
from data_enums_helpers import _normalise_eye, _to_gray, _red_cyan, _to_uint8, MP_FOLDER_KEYS, REG_DIR, _save_fig, DATA_DIR, _stretch_to_uint8, _clahe
from matplotlib import pyplot as plt
import numpy as np
import cv2
from rtnls_registration import Registration
from rtnls_registration.utils import plot_matches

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

        for exam in self.exams:
            # baseline exams (either V1 or V2) use a '-1' placeholder for their ExamBaselineID ref. This changes the value to None
            exam['ExamBaselineID'] = None if exam['ExamBaselineID'] == '-1' and exam['timepoint'].lower() in ['screening', 'baseline'] else exam['ExamBaselineID']

        # create a set of ExamBaselineIDs for the patient eyes
        baseline_exam_set = {str(e['ExamBaselineID']) for e in self.exams if e['timepoint'].lower() not in ['screening', 'baseline'] and e['ExamBaselineID']}

        for exam in self.exams:
            reference_baseline = exam['timepoint'].lower() in ('screening', 'baseline')
            if reference_baseline and str(exam['ExamID']) not in baseline_exam_set:
                continue
            if 'stimuli' not in exam:
                print(f"{exam['patient_id']} {exam['ExamID']}: no stimulus positions, so not paired")
                continue

            eye = _normalise_eye(exam['Eye'])
            timepoint = 'baseline' if reference_baseline else exam['timepoint'].lower()

            matches = [img for img in oct_scan_imgs if img['patient_id'] == exam['patient_id']
                       and img['exam_time'].lower() == timepoint and _normalise_eye(img['eye']) == eye]

            if not matches:
                print(f"{exam['patient_id']}_{exam['ExamID']}: no OCT SLO found for {eye} eye at {exam['timepoint']}")
                continue

            slo = matches[0]
            oct_mp_pairs.append({'patient_id': exam['patient_id'],
                                 'exam_id': exam['ExamID'],
                                 'bl_exam_id': exam['ExamID'] if reference_baseline else exam['ExamBaselineID'],
                                 'eye': exam['Eye'],
                                 'grid': exam['GridUsed'],
                                 'timepoint': 'Baseline' if reference_baseline else exam['timepoint'],
                                 'mp_still_path': exam['mp_still_path'],
                                 'stimuli': exam['stimuli'],
                                 'slo_path': slo['slo_path'],
                                 'ez_rpe_map_path': slo['ez_rpe_map_path'],
                                 'rpe_bm_map_path': slo['rpe_bm_map_path']})

        visit_order = {}
        for number, label in MP_FOLDER_KEYS.items():
            visit_order[label] = number

        # sort the pairs by the patient_id>eye laterality>visit... this helps with the order of plots,
        # which are now ordered by the timepoint
        return sorted(oct_mp_pairs, key=lambda pair: (pair['patient_id'], pair['eye'], visit_order.get(pair['timepoint'], 99), int(pair['exam_id'])))

    def mp_oct_fundus_registration(self, mp_oct_pairs):
        registered_pairs = []
        for pair in mp_oct_pairs:
            og_mp_img = np.array(Image.open(pair['mp_still_path']).transpose(Image.Transpose.ROTATE_90))
            slo_img = _to_uint8(np.array(Image.open(pair['slo_path'])))

            # I have had a series of fails for the registration and there are some workarounds to better improve the
            # number of anchor matches. However, this doesn't improve the matches for all. So I need some for loop
            # to iterate over a series of compounding image manipulations of the original mp still picture.
            # in order these are: stretch the 1st 99th %ile to 255> the usual uint8 conversion > Contrast Limited Adaptive Histogram Equalization on the
            # stretched image. Keep the label of each image version so a printed record of the summary can be put up on the console
            for version, mp_img in (('stretch', _stretch_to_uint8(og_mp_img)), ('>>8', _to_uint8(og_mp_img)),
                                    ('stretch+blur+CLAHE', _clahe(cv2.GaussianBlur(_stretch_to_uint8(og_mp_img), ksize=(5, 5), sigmaX=0)))):

                # register MP to OCT SLO using the 'Retinalysis-registration' module - see runner.py call for Github link
                for max_rotation in (10, 20, 5):
                    registrator = Registration(max_rotation_deg=max_rotation)
                    transform = registrator(mp_img, slo_img)
                    # number of matched points the registration was based on (0 means it failed)
                    n_matches = len(getattr(registrator, 'final_matches', []))

                    # state the scale and rotation in deg so that the break can work if result within an acceptable range
                    # of 1.75–1.90 +- 12° rotation and 1.82 scale (previously determined through troubleshooting)
                    p = transform.apply(np.array([[0, 0], [100, 0]], dtype=float))
                    scale = np.hypot(*(p[1] - p[0])) / 100
                    rotation_deg = np.degrees(np.arctan2(*(p[1] - p[0])[::-1]))

                    # this breaks at a successful series of fundus anchor matches and continues to the next reg img
                    if n_matches and 1.75 < scale < 1.90 and abs(rotation_deg) < 12:
                        break
                else:
                    # continue back to the next max rotation under the current image manipulation in the top for loop.
                    # Break if there is a configuration of rotation and manipulation that gives a successful result
                    # within the acceptable range
                    continue
                break
            # otherwise, give no matches and print a FAIL
            else:
                n_matches = 0

            transform_summary = (f'Registration based on {n_matches} matched points (scale {scale:.3f}, rotation {rotation_deg:+.1f}°, '
                                 f'max_rotation {max_rotation}, image: {version})' if n_matches else 'Registration FAILED')

            print(f"{pair['exam_id']} {pair['timepoint']}: {transform_summary}")

            # warp the MP image into the SLO's pixel frame (same size as the SLO)
            mp_warped = transform.warp(mp_img, slo_img.shape[:2])

            # create a 2 plot figure, showing the before and after registration
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6.4))

            ax1.imshow(_red_cyan(_to_gray(slo_img), _to_gray(mp_img)))
            ax1.set_title(f'Before registration', fontproperties=self.aavb_font)
            ax1.axis('off')

            ax2.imshow(_red_cyan(_to_gray(slo_img), _to_gray(mp_warped)))
            ax2.set_title(f'After registration', fontproperties=self.aavb_font)
            ax2.axis('off')

            # add AAVBio font and add a stroke to the cyan and red label text
            fig.text(0.99, 0.94, 'MP scan (transformed)', color='#00FFFF', fontproperties=self.aavb_font, ha='right', va='bottom')
            fig.text(0.99, 0.91, 'OCT scan (fixed)', color='#FF0000', fontproperties=self.aavb_font, ha='right', va='bottom')

            # print the figure title as well as the scale and rotation values of the mp scan about the centre point of the image
            fig.suptitle(f"Fundus registration: {pair['patient_id']}-{pair['eye']}_{pair['timepoint']}_ExamID: {pair['exam_id']}", font=self.aavb_font, fontsize=14)
            fig.text(0.5, 0.02, transform_summary, ha='center', va='bottom', font=self.aavb_font, fontsize=14)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.07, wspace=0.02)

            plot_matches(registrator)

            _save_fig(fig, self.output_dir, REG_DIR, f"{pair['patient_id']}_{pair['eye']}_{pair['timepoint']}_{pair['exam_id']}")

            plt.close('all')
            if n_matches:
                transf_coords = transform.apply(np.array([[stim['px_x'], stim['px_y']] for stim in pair['stimuli']]))
                for stim, (t_x, t_y) in zip(pair['stimuli'], transf_coords):
                    stim.update({'transf_px_x': float(t_x), 'transf_px_y': float(t_y)})

                registered_pairs.append({**pair,'transform_data': transform,'mp_img': mp_img, 'slo_img': _to_gray(slo_img),'transform_summary': transform_summary})

        # Create a transform data dump csv file, save in output folder
        fields = ['patient_id', 'exam_id', 'eye', 'timepoint', 'transform_summary', 'transform_data']
        os.makedirs(os.path.join(self.output_dir, DATA_DIR), exist_ok=True)
        csv_path = os.path.join(self.output_dir, DATA_DIR, "registration_data.csv")

        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row_pair in registered_pairs:
                row = {k: row_pair[k] for k in fields[:-1]}
                row['transform_data'] = json.dumps(row_pair['transform_data'].to_dict())
                writer.writerow(row)

        return registered_pairs
