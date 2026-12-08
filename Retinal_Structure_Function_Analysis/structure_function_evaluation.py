import numpy as np
from PIL import Image
from pykrige.ok import OrdinaryKriging
import os
import csv
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import statistics
from collections import Counter
from matplotlib.font_manager import FontProperties
from scipy.ndimage import distance_transform_edt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection

from data_enums_helpers import (_mp_matplotlib_colourmap, _clean_mask, _save_fig, QC_DIR, PER_EYE_DIR, AAVB_FONT,
                                PERILESION_DIR, DB_COLOUR_VALUES, _normalise_eye, EOS_DIR)

class StructureFunctionAnalysis:
    def __init__(self, registered_pairs, timestamp, px_per_deg, output_dir, aavb_font, locus_rad_on_slo, eos_dir):
        self.registered_pairs = registered_pairs
        self.px_per_deg = px_per_deg
        self.locus_rad_on_slo = locus_rad_on_slo
        self.output_dir = output_dir
        self.mp_cmap = _mp_matplotlib_colourmap()
        self.timestamp = timestamp
        self.aavb_font = aavb_font
        self.eos_dir = eos_dir

        # --- Ed notes ---
        # The MP stillImage.png has 1024 px over the "fieldDegreesX = 36.5°"  so:  1024 / 36.5 = 28.05 px/°
        # For the OCT SLO, it has 1536 px over a 30° field (presented in protocol), so:  1536 / 30 = 51.2 px/°
        # Transformation scale from registration, MP -> SLO px/°: 51.2 / 28.05 = 1.825
        # MP stimulus is Goldmann III, 0.43° diameter == 0.215° radius. On the MP still:  0.43° x 28.05 px/° = 12.1 px diameter or radius = 6 px
        # Therefore, on the SLO with correction: = 12.1 px diameter * 1.825 = 22.08 px or 11.04 px for stim radius

    # perilesion refers to the loss of a retinal layer/structure, be it EZ, ONL or RPE. loss and disrupted are defined
    # by the kwarg values in um
    def perilesion_function_mapping(self, retinal_layer, loss_um=0.1, disrupted_um=20, max_dist_deg=2):
        layer = retinal_layer.split('_')[0].upper()
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)
        box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round, pad=0.3')
        layer_dist_px = f'{layer.lower()}_loss_border_dist_px'
        perilesion_data = []
        bl_loss_masks = {}
        bl_perilesion_loci = {}
        layer_colour = {'EZ': 'red', 'RPE': 'blue'}

        for pair in self.registered_pairs:
            eye_key = (pair['patient_id'], pair['eye'])
            thickness = pair[retinal_layer][1]
            loss = _clean_mask(thickness, loss_um)
            disrupted = _clean_mask(thickness, disrupted_um)

            # px distance of each stimulus loci from the ret_layer loss border -- neg. inside the lesion, positive outside
            signed = np.where(loss, -distance_transform_edt(loss), distance_transform_edt(~loss))

            for s in pair['stimuli']:
                s[layer_dist_px] = float(signed[int(round(s['transf_px_y'])), int(round(s['transf_px_x']))])
                # save the degree here as well, just divide by 51.2 (which will almost always be the px_per_deg var
                s[layer_dist_px.replace('_px', '_deg')] = s[layer_dist_px] / self.px_per_deg

            stimuli = pair['stimuli']
            xs = [stim['transf_px_x'] for stim in stimuli]
            ys = [stim['transf_px_y'] for stim in stimuli]
            sens_range = [stim['sensitivity_db'] for stim in stimuli]

            # save the stimulus id against the distance and sensitivity of the loci bordering the lesion
            perilesion_loci = {}
            for s in stimuli:
                # set the max distance in degrees by getting the px distance lesion<>loci and multiplying by px_per_deg (i.e. 1536 / 30 = 51.2)
                if 0 < s[layer_dist_px] <= max_dist_deg * self.px_per_deg:
                    perilesion_loci[s['stimulus_id']] = {'dist_deg': s[layer_dist_px] / self.px_per_deg, 'sensitivity_db': s['sensitivity_db']}

            # add this visit's bordering loci to the list, each with its visit
            perilesion_data.extend({'patient_id': pair['patient_id'], 'eye': pair['eye'],
                                    'stimulus_id': s_id, 'timepoint': pair['timepoint'], **values} for s_id, values in perilesion_loci.items())

            loci_dist_deg = [values['dist_deg'] for values in perilesion_loci.values()]

            seen_sens_db = [values['sensitivity_db'] for values in perilesion_loci.values() if values['sensitivity_db'] >= 0]
            seen_loci = len(seen_sens_db)
            n_loci = len(loci_dist_deg)

            # gather the perilesion data from each locus that are within 2 deg of the lesion border - create summary
            visit_perilesion_summary = {'n_loci': n_loci,
                                        'n_neg_loci': n_loci - seen_loci,
                            'mean_loci_dist': round(statistics.mean(loci_dist_deg), 5) if n_loci else np.nan,
                            'sd_loci_dist': round(statistics.stdev(loci_dist_deg), 5) if n_loci > 1 else np.nan,
                            'mean_loci_sens': round(statistics.mean(seen_sens_db), 5) if seen_loci else np.nan,
                            'sd_loci_sens': round(statistics.stdev(seen_sens_db), 5) if seen_loci > 1 else np.nan}

            pair[f'{layer.lower()}_perilesion_visit_summary'] = visit_perilesion_summary

            # keep this visit's outlines on the pair, this is for the per-eye visit figure
            pair[f'{layer.lower()}_loss_mask'] = loss
            if layer == 'EZ':
                pair['ez_disrupted_mask'] = disrupted
            if pair['timepoint'] == 'Baseline':
                bl_perilesion_loci[eye_key] = {s_id: values['sensitivity_db'] for s_id, values in perilesion_loci.items()}

            baseline = bl_perilesion_loci.get(eye_key, {})
            pair[f'{layer.lower()}_bl_perilesion_loci'] = baseline
            bl_changes_db = []
            not_seen_counts = Counter()

            # calc the difference in loci dB between the baseline recording and that visit's
            for stim in stimuli:
                if stim['stimulus_id'] in baseline:
                    bl_db = baseline[stim['stimulus_id']]

                    if bl_db >= 0 and stim['sensitivity_db'] >= 0:
                        stim[f'{layer.lower()}_bl_perilesion_change_db'] = stim['sensitivity_db'] - bl_db
                        bl_changes_db.append(stim['sensitivity_db'] - bl_db)
                    else:
                        stim[f'{layer.lower()}_bl_perilesion_change_db'] = np.nan
                        # if a locus becomes <0 at a later visit timepoint, add to a counter --- this is something to monitor
                        not_seen_counts['not seen at baseline' if bl_db < 0 else 'became not seen'] += 1

            visit_perilesion_summary.update({'n_bl_loci': len(baseline),
                                             'mean_bl_loci_change_db': round(statistics.mean(bl_changes_db), 5) if bl_changes_db else np.nan,
                                             'sd_bl_loci_change_db': round(statistics.stdev(bl_changes_db), 5) if len(bl_changes_db) > 1 else np.nan,
                                             'n_bl_loci_became_not_seen': not_seen_counts['became not seen'],
                                             'n_bl_loci_not_seen_at_bl': not_seen_counts['not seen at baseline']})

            pair[f'{layer.lower()}_bl_perilesion_not_seen'] = dict(not_seen_counts)
            print(f"{layer} {pair['patient_id']} {pair['eye']} {pair['timepoint']}: not seen {dict(not_seen_counts)}")

            fig = plt.figure(figsize=(6, 6))
            ax = plt.gca()
            plt.imshow(pair['slo_img'], cmap='gray')
            plt.grid(alpha=0.3, color='white', linestyle='-')

            # draw the loci using a set px radius that scales with the image
            circles = [Circle((cs, cy), radius=self.locus_rad_on_slo) for cs, cy in zip(xs, ys)]
            loci_circles = PatchCollection(circles, cmap=self.mp_cmap, norm=mp_norm, edgecolor='white', linewidth=0.8, zorder=4)
            loci_circles.set_array(np.array(sens_range))
            ax.add_collection(loci_circles)

            # Add the sens value to the loci for clarity - change location depending on which eye it's for
            if pair['eye'].strip().lower() in ('os', 'left', 'l'):
                text_loc = ('right', 'top')
            else:
                text_loc = ('left', 'bottom')

            for stim in stimuli:
                sensitivity = stim['sensitivity_db']
                # move the stim id based on laterality
                plt.text(stim['transf_px_x'] + (-13 if pair['eye'].strip().lower() in ('os', 'left', 'l') else 13),
                         stim['transf_px_y'] + (13 if pair['eye'].strip().lower() in ('os', 'left', 'l') else -13)
                         , '<0' if sensitivity < 0 else str(sensitivity), ha=text_loc[0], va=text_loc[1],
                         fontsize=5, color='white', zorder=5)

            # circle the stimuli closest to the loss border at baseline, keep these circled for the remaining visits
            bl_circles = [Circle((stim['transf_px_x'], stim['transf_px_y']), radius=self.locus_rad_on_slo + 4) for stim in stimuli if stim['stimulus_id'] in baseline]
            ax.add_collection(PatchCollection(bl_circles, facecolor='none', edgecolor=layer_colour[layer], linewidth=2, zorder=4))

            # plt.scatter(stim['transf_px_x'], stim['transf_px_y'], s=40, facecolors='none', edgecolors=layer_colour[layer], linewidths=2)

            # for now I don't want the 20 micro 'disrupted' to be included -- ignore
            if layer == 'EZ':
                plt.contour(disrupted, levels=[0.5], colors='pink', linewidths=1)
                plt.text(0.03, 0.07, f'{layer} disrupted (≤{disrupted_um} µm)', color='pink', transform=plt.gca().transAxes,bbox=box)

            plt.contour(loss, levels=[0.5], colors=layer_colour[layer], linewidths=1)
            plt.text(0.03, 0.03, f'{layer} loss (0 µm)', color=layer_colour[layer], transform=plt.gca().transAxes, bbox=box)

            plt.text(0.03, 0.97,
                     f"Perilesion loci (≤{max_dist_deg:g}° of lesion border), n={n_loci} ({visit_perilesion_summary['n_neg_loci']} not seen)\n"
                     f"Mean distance: {visit_perilesion_summary['mean_loci_dist']:.2f} ± {visit_perilesion_summary['sd_loci_dist']:.2f}°\n"
                     f"Mean sensitivity: {visit_perilesion_summary['mean_loci_sens']:.1f} ± {visit_perilesion_summary['sd_loci_sens']:.1f} dB\n"
                     f"Baseline loci (n={len(baseline)}): {visit_perilesion_summary['mean_bl_loci_change_db']:+.1f} ± "                   
                     f"{visit_perilesion_summary['sd_bl_loci_change_db']:.1f} dB vs BL, {not_seen_counts['became not seen']} became not seen",
                     transform=plt.gca().transAxes, va='top', ha='left', fontsize=8, bbox=box)

            cbar = plt.colorbar(loci_circles, extend='min', label='Sensitivity (dB)', fraction=0.046, pad=0.04)
            cbar.minorticks_off()

            plt.xlabel('pixels')
            plt.ylabel('pixels')
            plt.title(f"{layer}_integrity: {pair['patient_id']}-{pair['eye']}_{pair['timepoint']}_ExamID: {pair['exam_id']}", font=self.aavb_font)

            # focus in on the stim grid
            # plt.xlim(min(xs) - margin_px, max(xs) + margin_px)
            # plt.ylim(max(ys) + margin_px, min(ys) - margin_px)

            _save_fig(fig, self.output_dir, os.path.join(PERILESION_DIR),
                      f"{pair['patient_id']}_{pair['eye']}_{pair['timepoint']}_{layer}_{pair['exam_id']}")

        # give every visit its eye's baseline loci, and compare those same loci at this visit
        for p in self.registered_pairs:
            baseline = bl_perilesion_loci.get((p['patient_id'], p['eye']), {})
            p[f'{layer.lower()}_bl_perilesion_loci'] = baseline
            not_seen_counts = Counter()

            for stim in p['stimuli']:
                if stim['stimulus_id'] in baseline:
                    bl_db = baseline[stim['stimulus_id']]

                    if bl_db >= 0 and stim['sensitivity_db'] >= 0:
                        stim[f'{layer.lower()}_bl_perilesion_change_db'] = stim['sensitivity_db'] - bl_db
                    else:
                        stim[f'{layer.lower()}_bl_perilesion_change_db'] = np.nan
                        not_seen_counts['not seen at baseline' if bl_db < 0 else 'became not seen'] += 1

        return perilesion_data

    def measure_thickness_at_stimulus_loci(self):
        for scan in self.registered_pairs:
            ez_um = scan['ez_thickness_map'][1]
            rpe_um = scan['rpe_thickness_map'][1]

            for stim in scan['stimuli']:
                x, y = stim['transf_px_x'], stim['transf_px_y']
                x_int, y_int = int(round(x)), int(round(y))

                if not (self.locus_rad_on_slo <= x < ez_um.shape[1] - self.locus_rad_on_slo and self.locus_rad_on_slo <= y <
                        ez_um.shape[0] - self.locus_rad_on_slo):
                    print(
                        f"{scan['exam_id']} {scan['timepoint']} {stim['stimulus_id']}: at ({x:.0f}, {y:.0f}) on a {ez_um.shape[1]}x{ez_um.shape[0]} SLO")

                # square window around the stimulus, and the pixels within its disk. Indexing is [row, column] = [y, x] --- got some AI help here!
                window = np.s_[y_int - self.locus_rad_on_slo:y_int + self.locus_rad_on_slo + 1, x_int - self.locus_rad_on_slo:x_int + self.locus_rad_on_slo + 1]
                yy, xx = np.ogrid[window]
                disk = (xx - x) ** 2 + (yy - y) ** 2 <= self.locus_rad_on_slo ** 2

                # thickness pixels under the stimulus, ignoring NaN (outside the OCT scan)
                ez_pixels = ez_um[window][disk]
                rpe_pixels = rpe_um[window][disk]
                ez_pixels = ez_pixels[~np.isnan(ez_pixels)]
                rpe_pixels = rpe_pixels[~np.isnan(rpe_pixels)]

                stim.update({'ez_thickness_um': ez_pixels.mean() if ez_pixels.size else np.nan,
                             'rpe_thickness_um': rpe_pixels.mean() if rpe_pixels.size else np.nan})

    # interpolate a function map around the stimulation sites and align with rpe/ez structural maps. Can be used to
    # investigate scotoma/EZ loss areas and progression. Spatial interpolation investigated using geospatial kriging methods.
    def create_interpolated_kriged_sensitivity_and_confidence_maps(self, slo_img_shape=(1536, 1536)):
        # Kriging for every SLO pixel from the transformed stimulus positions, gathered after registration.
        # SLO image shape, thrown to variable instead of 1536 x 1536 hardcoded
        h, w = slo_img_shape
        yy, xx = np.mgrid[0:h, 0:w]

        for scan in self.registered_pairs:
            stimuli = scan['stimuli']
            x_values = np.array([stim['transf_px_x'] for stim in stimuli])
            y_values = np.array([stim['transf_px_y'] for stim in stimuli])

            # -1 is set to 0 dB so the map doesn't bridge across the scotoma
            db_values = np.array([stim['sensitivity_db'] if stim['sensitivity_db'] >= 0 else 0 for stim in stimuli], dtype=float)

            # fit the variogram in degrees, so its range reads as a retinal distance (1536 px / 30 degrees = 51.2 px/deg)
            ok = OrdinaryKriging(x_values / self.px_per_deg, y_values / self.px_per_deg, db_values,
                                 variogram_model='spherical', variogram_parameters={'psill': 60, 'range': 6, 'nugget': 4},
                                 enable_plotting=False)

            # predict on a coarse grid (every 'step' px), then resize to full SLO resolution
            grid_x = np.arange(0, w, step=8) / self.px_per_deg
            grid_y = np.arange(0, h, step=8) / self.px_per_deg
            z, variance = ok.execute('grid', grid_x, grid_y)

            kriged_db_map = np.array(Image.fromarray(np.asarray(z, dtype=np.float32)).resize((w, h), Image.Resampling.BILINEAR))
            kriging_variance_map = np.array(Image.fromarray(np.asarray(variance, dtype=np.float32)).resize((w, h), Image.Resampling.BILINEAR))

            # blank everything outside the outermost stimuli (I don't want kriging to extrapolate outside the mp area)
            hull = Delaunay(np.column_stack([x_values, y_values]))
            outside = hull.find_simplex(np.column_stack([xx.ravel(), yy.ravel()])).reshape(h, w) < 0
            kriged_db_map[outside] = np.nan
            kriging_variance_map[outside] = np.nan

            # store on the scan for plotting and pixel pairing later. np.clip() the sensitivity info to MAIA's 0-36 dB stim range
            scan['kriged_db_map'] = np.clip(kriged_db_map, 0, 36)
            scan['kriging_variance_map'] = kriging_variance_map
            scan['kriging_model'] = ok

            # read the kriged map (and its variance) at each stimulus centre; stimuli outside the SLO get NaN
            for stim in stimuli:
                x_int, y_int = int(round(stim['transf_px_x'])), int(round(stim['transf_px_y']))
                stim['kriged_db'] = float(scan['kriged_db_map'][y_int, x_int])
                stim['kriging_variance_db2'] = float(kriging_variance_map[y_int, x_int])

        # visual for the readout fo reach map, turn off via the kwarg in function
        # one bin per whole dB (0-36), so each value gets its own colour from the list, in order
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)

        for scan in self.registered_pairs:
            seen_loci = np.array([stim['sensitivity_db'] >= 0 for stim in scan['stimuli']])
            image_name = f"{scan['patient_id']}_{scan['eye']}_{scan['timepoint']}_{scan['exam_id']}"
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
            fig.suptitle(f"{scan['patient_id']}-{scan['eye']}_{scan['timepoint']} ExamID: {scan['exam_id']}", font=self.aavb_font)

            xs = [s['transf_px_x'] for s in scan['stimuli']]
            ys = [s['transf_px_y'] for s in scan['stimuli']]

            ax1.imshow(scan['slo_img'], cmap='gray')
            ax1.set_title('Kriged sensitivity (dB)')
            ax1.grid(alpha=0.3, color='white')
            ax1.set_xlabel('pixels')
            ax1.set_ylabel('pixels')
            ax1.scatter([~seen_loci], [~seen_loci], s=40, color=DB_COLOUR_VALUES['<0'], edgecolor='white', linewidth=0.8, zorder=4)

            im1 = ax1.imshow(scan['kriged_db_map'], cmap=self.mp_cmap, norm=mp_norm, alpha=0.7)
            cbar = fig.colorbar(im1, ax=ax1, fraction=0.046, ticks=range(0, 37, 6), label='Sensitivity (dB)')
            cbar.minorticks_off()

            im2 = ax2.imshow(scan['kriging_variance_map'], cmap='magma_r')
            ax2.set_title('Kriging variance (dB²)')
            ax2.grid(alpha=0.3, color='grey')
            ax2.set_xlabel('pixels')
            fig.colorbar(im2, ax=ax2, fraction=0.046, label='Kriging variance (dB²)')

            _save_fig(fig, self.output_dir, os.path.join(QC_DIR, 'kriged_maps'), f"{image_name}_kriged_sensitivity")

    # --- Ed notes ---
    # im2 shows the Kriging variance, or degree of certainty, in dB². At each stim point the SD is ~13dB² == ~3.6 dB
    # in the darker areas, the further from stim points, a value of 50dB² == 7 dB. SO with this we can see at
    # interpolated regions between stim points values may deviate ~7 dB, whereas it's with 4 dB at/very close to
    # stim points. Noise and the prediction grid layout causes there to be some uncertainty as the site of the stim,
    # hence why there is still 4 dB of SD rather than 0.

    # one figure per eye: a row per visit (in time order). Columns = EZ perilesion, RPE perilesion, kriged sensitivity.
    # Run after both perilesion_function_mapping calls and the kriging, which store the masks and maps it draws
    def plot_visits_per_eye(self):
        font = FontProperties(fname=AAVB_FONT, size=12)
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)

        # group the scans by eye. They're already sorted patient > eye > visit, so each list is in visit order
        eyes = {}
        for scan in self.registered_pairs:
            eyes.setdefault((scan['patient_id'], scan['eye']), []).append(scan)

        for (patient_id, eye), scans in eyes.items():
            fig, axes = plt.subplots(len(scans), 3, figsize=(11, 3.8 * len(scans)), squeeze=False, layout='constrained')

            for row, scan in zip(axes, scans):
                stims = scan['stimuli']
                xs = [s['transf_px_x'] for s in stims]
                ys = [s['transf_px_y'] for s in stims]
                sens = [max(s['sensitivity_db'], 0) for s in stims]

                # EZ and RPE columns: SLO, outlines, stimuli coloured by sensitivity
                for ax, layer in zip(row[:2], ('EZ', 'RPE')):
                    ax.imshow(scan['slo_img'], cmap='gray')
                    if layer == 'EZ':
                        ax.contour(scan['ez_disrupted_mask'], levels=[0.5], colors='orange', linewidths=1)
                        ax.contour(scan[f'{layer.lower()}_loss_mask'], levels=[0.5], colors='red', linewidths=1.5)
                    else:
                        ax.contour(scan[f'{layer.lower()}_loss_mask'], levels=[0.5], colors='blue', linewidths=1.5)

                    ax.scatter(xs, ys, c='black', s=14)
                    for stim in stims:
                        sensitivity = stim['sensitivity_db']
                        ax.text(stim['transf_px_x'], stim['transf_px_y'],'<0' if sensitivity < 0 else str(sensitivity),
                                ha='center', va='center', fontsize=3, color='white')

                    ax.set_title(f"{scan['timepoint']} - {layer} layer (ExamID: {scan['exam_id']})", fontsize=10)

                # kriged column
                row[2].imshow(scan['slo_img'], cmap='gray')
                im = row[2].imshow(scan['kriged_db_map'], cmap=self.mp_cmap, norm=mp_norm, alpha=0.8)
                row[2].set_title(f"{scan['timepoint']}: Kriged sensitivity", fontsize=9)

            colour_bar = fig.colorbar(im, ax=axes, ticks=range(0, 37, 6), label='Sensitivity (dB)', fraction=0.02)
            colour_bar.minorticks_off()
            fig.suptitle(f"{patient_id} {eye}: EZ loss/disrupted (red; orange), RPE loss (blue), kriged sensitivity by visit", font=font)
            _save_fig(fig, self.output_dir, PER_EYE_DIR, f"{patient_id}_{eye}_visits")

    def edge_of_scotoma_vs_perilesion(self, sf_data):
        oes = [os.path.join(self.eos_dir, f) for f in os.listdir( self.eos_dir) if f.endswith('.csv')]
        final_oes_file  = max(oes, key=os.path.getmtime)

        with open(final_oes_file, newline='') as eos_csv:
            reader = csv.DictReader(eos_csv)

            # I need to gather all visits and all baseline datarows BUT not those from the Baseline or Screenign that were
            # not used for future baseline comparisons
            eos_dict = [{"patient_id":row['SUBJID'], "eye": _normalise_eye(row['EYELAT']), "visit":"".join(row['AVISIT'].split()),
                         'stimulus_id': row['STIMID'][-2:], 'eos_sensitivity_db': int(row['STIMULUS_INTENSITY'])}
                        for row in reader
                        if row['ABLFL'] == "Y" or "".join(row['AVISIT'].split()) not in ('Screening', 'Baseline')]

        eos_lookup = {(r['patient_id'], r['eye'], r['visit'], r['stimulus_id']): r['eos_sensitivity_db'] for r in eos_dict}

        for row in sf_data:
                key = (row['patient_id'], row['eye'], row['timepoint'], row['stimulus_id'])
                row['eos_sensitivity_db'] = eos_lookup.get(key, np.nan)
                row['sf_eos_dB_differnce'] = row['eos_sensitivity_db'] - row['sensitivity_db']

        n_matched = sum(not np.isnan(row['eos_sensitivity_db']) for row in sf_data)
        print(f"Total EOS loci: {len(eos_lookup)} // sf_data rows matched: {n_matched}/{len(sf_data)}")

        return sf_data
