import numpy as np
from PIL import Image
from pykrige.ok import OrdinaryKriging
import os
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.font_manager import FontProperties
from mp_oct_enums_helpers import _mp_matplotlib_colourmap, AAVB_FONT, _clean_mask

class StructureFunctionAnalysis:
    def __init__(self, registration_data, timestamp, px_per_deg, output_dir, stim_radius=11):
        self.registration_data = registration_data
        self.px_per_deg = px_per_deg
        self.stim_radius = stim_radius
        self.output_dir = output_dir
        self.mp_cmap = _mp_matplotlib_colourmap()
        self.sf_data = []
        self.timestamp = timestamp

        # --- Ed notes ---
        # The MP stillImage.png has 1024 px over the "fieldDegreesX = 36.5°"  so:  1024 / 36.5 = 28.05 px/°
        # For the OCT SLO, it has 1536 px over a 30° field (presented in protocol), so:  1536 / 30 = 51.2 px/°
        # Transformation scale from registration, MP -> SLO px/°: 51.2 / 28.05 = 1.825
        # MP stimulus is Goldmann III, 0.43° diameter == 0.215° radius. On the MP still:  0.43° x 28.05 px/° = 12.1 px diameter or radius = 6 px
        # Therefore, on the SLO with correction: = 12.1 px diameter * 1.825 = 22.08 px or 11.04 px for stim radius

    def direct_structure_function_measurement(self):
        for scan in self.registration_data:
            ez_um = scan['ez_px_thicknesses'][1]
            rpe_um = scan['rpe_px_thicknesses'][1]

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

                self.sf_data.append({'patient_id': scan['patient_id'],
                                'exam_id': scan['exam_id'],
                                'eye': scan['eye'],
                                'timepoint': scan['timepoint'],
                                'stimulus_id': stim['id'],
                                'sensitivity_db': stim['sensitivity_db'],
                                'transf_px_x': round(float(x), 1),
                                'transf_px_y': round(float(y), 1),
                                'ez_thickness_at_loci': ez_pixels.mean() if ez_pixels.size else np.nan,
                                'rpe_thickness_at_loci': rpe_pixels.mean() if rpe_pixels.size else np.nan,
                                'ez_px_thicknesses': scan['ez_px_thicknesses'],
                                'rpe_px_thicknesses': scan['rpe_px_thicknesses'],
                                'rpe_lesion_loci_distance': stim['rpe_px_thicknesses_dist'],
                                'ez_lesion_loci_distance': stim['ez_px_thicknesses_dist'],
                                })


        return self.sf_data


    # interpolate a function map around the stimulation sites and align with rpe/ez structural maps. Can be used to
    # investigate scotoma/EZ loss areas and progression
    # Spatial interpolation investigated using geospatial kriging methods.
    def interpolated_kriged_sensitivity_map(self, slo_img_shape=(1536, 1536), plot_kriged_db_heat_map = True):
        save_dir = os.path.join(self.output_dir, f"Kriged interpolated sensitivity maps_{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

        # Kriging for every SLO pixel from the transformed stimulus positions, gathered after registration.
        # SLO image shape, thrown to variable instead of 1536 x 1536 hardcoded
        h, w = slo_img_shape
        yy, xx = np.mgrid[0:h, 0:w]

        for scan in self.registration_data:
            stimuli = scan['stimuli']
            x_values = np.array([stim['transf_px_x'] for stim in stimuli])
            y_values = np.array([stim['transf_px_y'] for stim in stimuli])

            # -1 is set to 0 dB so the map doesn't bridge across the scotoma
            db_values = np.array([stim['sensitivity_db'] if stim['sensitivity_db'] >= 0 else 0 for stim in stimuli], dtype=float)

            # fit the variogram in degrees, so its range reads as a retinal distance (1536 px / 30 degrees = 51.2 px/deg)
            ok = OrdinaryKriging(x_values / self.px_per_deg, y_values / self.px_per_deg, db_values,
                                 variogram_model='spherical', nlags=6, enable_plotting=False)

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
            scan['sens_var_map'] = kriging_variance_map
            scan['kriging_model'] = ok

        # visual for the readout fo reach map, turn off via the kwarg in function
        # one bin per whole dB (0-36), so each value gets its own colour from the list, in order
        mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), self.mp_cmap.N)

        if plot_kriged_db_heat_map:
            for scan in self.registration_data:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), layout='constrained')
                ax1.imshow(scan['slo_img'], cmap='gray')
                im1 = ax1.imshow(scan['kriged_db_map'], cmap=self.mp_cmap, norm=mp_norm, alpha=0.7)
                ax1.set_title('Kriged sensitivity (dB)')
                cbar = fig.colorbar(im1, ax=ax1, fraction=0.046, ticks=range(0, 37, 6), label='Sensitivity (dB)')
                cbar.minorticks_off()
                im2 = ax2.imshow(scan['sens_var_map'], cmap='magma_r')
                ax2.set_title('Kriging variance (dB²)')
                fig.colorbar(im2, ax=ax2, fraction=0.046, label='Kriging variance (dB²)')
                ax1.grid(alpha=0.3, color='white')
                ax1.set_xlabel('pixels')
                ax1.set_ylabel('pixels')
                ax2.set_ylabel('pixels')
                plt.show()

                image_name = f"{scan['patient_id']}_{scan['exam_id']}_{scan['eye']}_{scan['timepoint']}"
                save_path = os.path.join(save_dir, f"{image_name}_transformed_MP_overlay.png")

                print(f"Saved: {save_path}")
                fig.savefig(save_path, dpi=300 ,format='png', pad_inches=0.1)

        # --- Ed notes ---
        # im2 shows the Kriging variance, or degree of certainty, in dB². At each stim point the SD is ~13dB² == ~3.6 dB
        # in the darker areas, the further from stim points, a value of 50dB² == 7 dB. SO with this we can see at
        # interpolated regions between stim points values may deviate ~7 dB, whereas it's with 4 dB at/very close to
        # stim points. Noise and the prediction grid layout causes there to be some uncertainty as the site of the stim,
        # hence why there is still 4 dB of SD rather than 0.



    def perilesion_function_mapping(self, reg_data, edge_colours='yellow'):
        font = FontProperties(fname=AAVB_FONT, size=10)

        # dict of loci ids that you want to be circled in yellow
        highlighted_stim_ids = {}
        for scan in reg_data:
            ez = scan['ez_px_thicknesses'][1]
            stimuli = scan['stimuli']
            xs = [stim['transf_px_x'] for stim in stimuli]
            ys = [stim['transf_px_y'] for stim in stimuli]
            sens_range = [max(stim['sensitivity_db'], 0) for stim in stimuli]

            plt.figure(figsize=(6, 6))
            plt.imshow(scan['slo_img'], cmap='gray')

            mp_cmap = _mp_matplotlib_colourmap()
            mp_norm = BoundaryNorm(np.arange(-0.5, 37.5, 1), mp_cmap.N)

            # EZ loss (0 um)
            plt.contour(_clean_mask(ez, 0.5), levels=[0.5], colors='red', linewidths=1)
            # disrupted EZ border (0-20 um)
            plt.contour(_clean_mask(ez, 20), levels=[0.5], colors='orange', linewidths=1)
            plt.grid(alpha=0.3, color='white', linestyle='-')
            sc = plt.scatter(xs, ys, c=sens_range, cmap=mp_cmap, norm=mp_norm, s=30, linewidths=1, edgecolors='white')

            # circle the suspect stimuli
            for stim in stimuli:
                if stim['id'] in highlighted_stim_ids:
                    plt.scatter(stim['transf_px_x'], stim['transf_px_y'], s=250, facecolors='none',
                                edgecolors=edge_colours, linewidths=2)

            cbar = plt.colorbar(sc, ticks=range(0, 37, 6), label='Sensitivity (dB)', fraction=0.046, pad=0.04)
            plt.text(0.03, 0.07, 'EZ loss (0 µm)', color='red', transform=plt.gca().transAxes)
            plt.text(0.03, 0.03, 'EZ disrupted (≤ 20 µm)', color='orange', transform=plt.gca().transAxes)
            cbar.minorticks_off()
            plt.xlabel('pixels')
            plt.ylabel('pixels')
            plt.tight_layout()
            plt.title(f"{scan['patient_id']}: EZ_integrity_{scan['exam_id']}_{scan['eye']}_{scan['timepoint']}",
                      font=font)
            plt.show()

    # def perilesion_sf_analysis(self):

    # def scotoma_and_layer_loss_correlation(self):