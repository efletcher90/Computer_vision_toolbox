import numpy as np
from PIL import Image
from pykrige.ok import OrdinaryKriging
import os
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import statistics
from matplotlib.font_manager import FontProperties
from scipy.ndimage import distance_transform_edt
from data_enums_helpers import _mp_matplotlib_colourmap, _clean_mask, _save_fig, QC_DIR, PER_EYE_DIR, AAVB_FONT

class StructureFunctionAnalysis:
    def __init__(self, registered_pairs, timestamp, px_per_deg, output_dir, aavb_font, stim_radius=11):
        self.registered_pairs = registered_pairs
        self.px_per_deg = px_per_deg
        self.stim_radius = stim_radius
        self.output_dir = output_dir
        self.mp_cmap = _mp_matplotlib_colourmap()
        self.timestamp = timestamp
        self.aavb_font = aavb_font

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
        layer_dist_px = f'{layer.lower()}_loss_border_dist_px'
        perilesion_data = []

        for scan in self.registered_pairs:
            thickness = scan[retinal_layer][1]
            loss = _clean_mask(thickness, loss_um)
            disrupted = _clean_mask(thickness, disrupted_um)

            # px distance of each stimulus loci from the ret_layer loss border -- neg. inside the lesion, positive outside
            signed = np.where(loss, -distance_transform_edt(loss), distance_transform_edt(~loss))
            for s in scan['stimuli']:
                s[layer_dist_px] = float(signed[int(round(s['transf_px_y'])), int(round(s['transf_px_x']))])

                # save the degree here as well, just divide by 51.2 (which will almost always be the px_per_deg var
                s[layer_dist_px.replace('_px', '_deg')] = s[layer_dist_px] / self.px_per_deg

            stimuli = scan['stimuli']
            xs = [stim['transf_px_x'] for stim in stimuli]
            ys = [stim['transf_px_y'] for stim in stimuli]
            sens_range = [max(stim['sensitivity_db'], 0) for stim in stimuli]

            # save the stimulus id against the distance and sensitivity of the loci bordering the lesion
            lesion_bordering_loci = {}

            for s in stimuli:
                if 0 < s[layer_dist_px] <= max_dist_deg * self.px_per_deg:
                    lesion_bordering_loci[s['stimulus_id']] = {'dist_deg': s[layer_dist_px] / self.px_per_deg, 'sensitivity_db': s['sensitivity_db']}

            # add this visit's bordering loci to the list, each with its visit
            perilesion_data.extend({'patient_id': scan['patient_id'], 'eye': scan['eye'],
                                    'stimulus_id': s_id, 'timepoint': scan['timepoint'], **values} for s_id, values in lesion_bordering_loci.items())

            disrupted = np.logical_or(disrupted, loss)

            # keep this visit's outlines on the scan, this is for the per-eye visit figure
            scan[f'{layer.lower()}_loss_mask'] = loss
            if layer == 'EZ':
                scan['ez_disrupted_mask'] = disrupted

            fig = plt.figure(figsize=(6, 6))
            plt.imshow(scan['slo_img'], cmap='gray')

            plt.grid(alpha=0.3, color='white', linestyle='-')
            sc = plt.scatter(xs, ys, c=sens_range, cmap=self.mp_cmap, norm=mp_norm, s=30, linewidths=1, edgecolors='white')

            # circle the stimuli closest outside the loss border
            for stim in stimuli:
                if stim['stimulus_id'] in lesion_bordering_loci:
                    plt.scatter(stim['transf_px_x'], stim['transf_px_y'], s=80, facecolors='none',edgecolors='red', linewidths=0.8)

            loci_dist_deg = [values['dist_deg'] for values in lesion_bordering_loci.values()]
            loci_sens_db = [max(values['sensitivity_db'], 0) for values in lesion_bordering_loci.values()]

            # gather the perilesion data from each locus that are within 2 deg of the lesion border
            n_loci = len(loci_dist_deg)
            perilesion_loci_summary = {'n_loci': n_loci,
                            'mean_loci_dist': round(statistics.mean(loci_dist_deg), 5) if n_loci else np.nan,
                            'sd_loci_dist': round(statistics.stdev(loci_dist_deg), 5) if n_loci > 1 else np.nan,
                            'mean_loci_sens': round(statistics.mean(loci_sens_db), 5) if n_loci else np.nan,
                            'sd_loci_sens': round(statistics.stdev(loci_sens_db), 5) if n_loci > 1 else np.nan}

            scan[f'{layer.lower()}_perilesion_summary'] = perilesion_loci_summary

            if layer == 'EZ':
                plt.contour(disrupted, levels=[0.5], colors='blue', linewidths=1)
                plt.text(0.03, 0.07, f'{layer} disrupted (≤{disrupted_um} µm)', color='blue',transform=plt.gca().transAxes)

            plt.contour(loss, levels=[0.5], colors='red', linewidths=1)
            plt.text(0.03, 0.03, f'{layer} loss (0 µm)', color='red', transform=plt.gca().transAxes)

            box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
            plt.text(0.03, 0.97,
                     f"Perilesion loci (≤{max_dist_deg:g}° of lesion border), n={n_loci}\n"
                     f"Mean distance: {perilesion_loci_summary['mean_loci_dist']:.2f} ± {perilesion_loci_summary['sd_loci_dist']:.2f}°\n"
                     f"Mean sensitivity: {perilesion_loci_summary['mean_loci_sens']:.1f} ± {perilesion_loci_summary['sd_loci_sens']:.1f} dB",
                     transform=plt.gca().transAxes, va='top', ha='left', fontsize=8, bbox=box)

            cbar = plt.colorbar(sc, ticks=range(0, 37, 6), label='Sensitivity (dB)', fraction=0.046, pad=0.04)
            cbar.minorticks_off()
            plt.xlabel('pixels')
            plt.ylabel('pixels')
            plt.title(f"{layer}_integrity: {scan['patient_id']}-{scan['eye']}_{scan['timepoint']}_ExamID: {scan['exam_id']}", font=self.aavb_font)

            _save_fig(fig, self.output_dir, os.path.join(QC_DIR, 'perilesion_maps'), f"{scan['patient_id']}_{scan['eye']}_{scan['timepoint']}_{scan['exam_id']}_{layer}")

        return perilesion_data

    def measure_thickness_at_stimulus_loci(self):
        for scan in self.registered_pairs:
            ez_um = scan['ez_thickness_map'][1]
            rpe_um = scan['rpe_thickness_map'][1]

            for stim in scan['stimuli']:
                x, y = stim['transf_px_x'], stim['transf_px_y']
                x_int, y_int = int(round(x)), int(round(y))

                # square window around the stimulus, and the pixels within its disk. Indexing is [row, column] = [y, x] --- got some AI help here!
                window = np.s_[y_int - self.stim_radius:y_int + self.stim_radius + 1, x_int - self.stim_radius:x_int + self.stim_radius + 1]
                yy, xx = np.ogrid[window]
                disk = (xx - x) ** 2 + (yy - y) ** 2 <= self.stim_radius ** 2

                # thickness pixels under the stimulus, ignoring NaN (outside the OCT scan)
                ez_pixels = ez_um[window][disk]
                rpe_pixels = rpe_um[window][disk]
                ez_pixels = ez_pixels[~np.isnan(ez_pixels)]
                rpe_pixels = rpe_pixels[~np.isnan(rpe_pixels)]

                stim.update({'ez_thickness_um': ez_pixels.mean() if ez_pixels.size else np.nan,
                             'rpe_thickness_um': rpe_pixels.mean() if rpe_pixels.size else np.nan})

    # interpolate a function map around the stimulation sites and align with rpe/ez structural maps. Can be used to
    # investigate scotoma/EZ loss areas and progression
    # Spatial interpolation investigated using geospatial kriging methods.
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

            # predict on a coarse grid (every `step` px), then resize to full SLO resolution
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

            for stim in stimuli:
                x_int, y_int = int(round(stim['transf_px_x'])), int(round(stim['transf_px_y']))
                stim['kriged_db'] = float(scan['kriged_db_map'][y_int, x_int])
                stim['kriging_variance_db2'] = float(kriging_variance_map[y_int, x_int])

        # visual for the readout fo reach map, turn off via the kwarg in function
        # one bin per whole dB (0-36), so each value gets its own colour from the list, in order
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)

        for scan in self.registered_pairs:

            image_name = f"{scan['patient_id']}_{scan['eye']}_{scan['timepoint']}_{scan['exam_id']}"

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
            fig.suptitle(
                f"{scan['patient_id']}-{scan['eye']}_{scan['timepoint']} ExamID: {scan['exam_id']}", font=self.aavb_font)

            ax1.imshow(scan['slo_img'], cmap='gray')
            im1 = ax1.imshow(scan['kriged_db_map'], cmap=self.mp_cmap, norm=mp_norm, alpha=0.7)
            ax1.set_title('Kriged sensitivity (dB)')
            cbar = fig.colorbar(im1, ax=ax1, fraction=0.046, ticks=range(0, 37, 6), label='Sensitivity (dB)')
            cbar.minorticks_off()
            im2 = ax2.imshow(scan['kriging_variance_map'], cmap='magma_r')
            ax2.set_title('Kriging variance (dB²)')
            fig.colorbar(im2, ax=ax2, fraction=0.046, label='Kriging variance (dB²)')
            ax1.grid(alpha=0.3, color='white')
            ax2.grid(alpha=0.3, color='grey')
            ax1.set_xlabel('pixels')
            ax1.set_ylabel('pixels')
            ax2.set_xlabel('pixels')

            _save_fig(fig, self.output_dir, os.path.join(QC_DIR, 'kriged_maps'), f"{image_name}_kriged_sensitivity")

    # --- Ed notes ---
    # im2 shows the Kriging variance, or degree of certainty, in dB². At each stim point the SD is ~13dB² == ~3.6 dB
    # in the darker areas, the further from stim points, a value of 50dB² == 7 dB. SO with this we can see at
    # interpolated regions between stim points values may deviate ~7 dB, whereas it's with 4 dB at/very close to
    # stim points. Noise and the prediction grid layout causes there to be some uncertainty as the site of the stim,
    # hence why there is still 4 dB of SD rather than 0.

    # one figure per eye: a row per visit (in time order). Columns = EZ perilesion, RPE perilesion, kriged sensitivity.
    # Run after both perilesion_function_mapping calls and the kriging, which store the masks and maps it draws
    def plot_visits_per_eye(self, margin_px=60):
        font = FontProperties(fname=AAVB_FONT, size=12)
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)

        # group the scans by eye; they're already sorted patient > eye > visit, so each list is in visit order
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

                    ax.scatter(xs, ys, c=sens, cmap=self.mp_cmap, norm=mp_norm, s=14, edgecolors='white', linewidths=1)
                    ax.set_title(f"{scan['timepoint']} (Exam ID:{scan['exam_id']}): {layer} layer", fontsize=10)

                # kriged column
                row[2].imshow(scan['slo_img'], cmap='gray')
                im = row[2].imshow(scan['kriged_db_map'], cmap=self.mp_cmap, norm=mp_norm, alpha=0.8)
                row[2].set_title(f"{scan['timepoint']}: kriged sensitivity", fontsize=9)

                # zoom every panel to the stimulus grid, so the lesion fills the panel
                for ax in row:
                    ax.set_xlim(min(xs) - margin_px, max(xs) + margin_px)
                    ax.set_ylim(max(ys) + margin_px, min(ys) - margin_px)
                    ax.axis('off')

            cbar = fig.colorbar(im, ax=axes, ticks=range(0, 37, 6), label='Sensitivity (dB)', fraction=0.02)
            cbar.minorticks_off()
            fig.suptitle(f"{patient_id} {eye}: EZ / RPE loss (red), EZ disrupted (orange), kriged sensitivity by visit", font=font)
            _save_fig(fig, self.output_dir, PER_EYE_DIR, f"{patient_id}_{eye}_visits")






    # def scotoma_and_layer_loss_correlation(self):