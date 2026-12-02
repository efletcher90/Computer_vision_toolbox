from data_enums_helpers import _rgb_to_thickness
import numpy as np
from PIL import Image
from data_enums_helpers import _clean_mask
import matplotlib.pyplot as plt

class OctThicknessMapper:
    def __init__(self, registered_pairs, ez_lut_csv, rpe_lut_csv, aavb_font):
        self.registered_pairs = registered_pairs
        self.ez_lut_csv = ez_lut_csv
        self.rpe_lut_csv = rpe_lut_csv
        self.aavb_font = aavb_font

    def get_pixel_thickness_values(self):
        ez_thickness_values = []
        rpe_thickness_values = []

        for pair in self.registered_pairs:
            ez_img = pair['ez_rpe_map_path']
            rpe_img = pair['rpe_bm_map_path']

            # each entry is a tuple of the map and thickness data (ndarrays; or None if the map is missing)
            ez_values = _rgb_to_thickness(ez_img, self.ez_lut_csv) if ez_img else None
            rpe_values = _rgb_to_thickness(rpe_img, self.rpe_lut_csv) if rpe_img else None

            ez_thickness_values.append(ez_values)
            rpe_thickness_values.append(rpe_values)

            # add this visit's thicknesses to its own pair for later use
            pair.update({'ez_thickness_map': ez_values, 'rpe_thickness_map': rpe_values})

        return ez_thickness_values, rpe_thickness_values

    # alignment of the ez and rpe structure hulls on the gs slo still img at visit timepoints
    def raw_layer_loss_maps_to_slo(self):
        for pair in self.registered_pairs:
            plt.figure(figsize=(6, 6))
            plt.imshow(pair['slo_img'], cmap='gray')
            plt.contour(_clean_mask(pair['ez_thickness_map'][1], 0.5), levels=[0.5], colors='red')
            plt.contour(_clean_mask(pair['rpe_thickness_map'][1], 0.5), levels=[0.5], colors='blue')

            box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
            plt.text(0.03, 0.07, f'EZ loss (EZ–RPE @ 0 µm)', color='red', transform=plt.gca().transAxes, va='top', ha='left', fontsize=8, bbox=box)
            plt.text(0.03, 0.03, 'RPE loss (RPE–BM @ 0 µm)', color='blue', transform=plt.gca().transAxes, va='top', ha='left', fontsize=8, bbox=box)
            plt.grid(alpha=0.3, color='white')
            plt.xlabel('pixels')
            plt.ylabel('pixels')
            plt.title(f"Raw EZ/RPE loss boundaries: {pair['patient_id']}-{pair['eye']}_{pair['timepoint']}_ExamID: {pair['exam_id']}",font=self.aavb_font)
            plt.show()

    def overlay_rgb_maps(self, min_um=0, max_um=30):
        for pair in self.registered_pairs:
            slo = Image.fromarray(pair['slo_img']).convert("RGB")

            for key, values in (('ez_rpe_map_path', pair['ez_thickness_map']), ('rpe_bm_map_path', pair['rpe_thickness_map'])):
                rgb, thickness = values
                map_img = Image.fromarray(rgb)

                # Keeps mask of pixels within the thickness range, any others == False and therefore is excluded
                # from the overlay. We're only interested in thicknesses of these tissues at lesion or perilesion
                in_range = (thickness >= min_um) & (thickness <= max_um)
                mask = Image.fromarray(in_range.astype(np.uint8) * 255)

                # maps and SLO are expected to be the same size (1536x1536px) -- give debug error if not
                if map_img.size != slo.size:
                    raise ValueError(f"{pair['exam_id']} {key}: map is {map_img.size}, SLO is {slo.size}")

                # map colour where the mask is white, SLO everywhere else
                pair[f'{key}_thickness_overlay'] = Image.composite(map_img, slo, mask)
