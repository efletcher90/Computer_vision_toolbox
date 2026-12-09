from Retinal_Structure_Function_Analysis.loci_mapping import MicroperimetryParser, MicroperimetryCoordinateCalculator, FundusOverlayRenderer
from Retinal_Structure_Function_Analysis.oct_thickness_mapping import OctThicknessMapper
from Retinal_Structure_Function_Analysis.fundus_registration import FundusRegistrator
from Retinal_Structure_Function_Analysis.structure_function_stats import StructureFunctionStatistics
from Retinal_Structure_Function_Analysis.structure_function_evaluation import StructureFunctionAnalysis
from Retinal_Structure_Function_Analysis.data_enums_helpers import (DB_COLOUR_VALUES, MP_DIR, OUTPUT_DIR, OCT_DIR, METADATA_KEYS,
                                                                    AAVB_FONT, EZ_LUT, RPE_LUT, SLO_PX_PER_DEG,
                                                                    _create_sf_data_table, _save_csv, EOS_DIR, AAVB_LITGRN,AAVB_DRKGRN)
import os
import time
from matplotlib.font_manager import FontProperties

def main():
    timestamp=time.strftime("%Y-%m-%d_%H%M")
    run_dir = os.path.join(OUTPUT_DIR, f"run_{timestamp}")
    aavb_font = FontProperties(fname=AAVB_FONT, size=10)
    locus_rad_on_slo = 11

    # Create mp_parser instance to gather microperimetry (mp) data from the xml files
    mp_parser = MicroperimetryParser(MP_DIR, METADATA_KEYS)
    mp_files = mp_parser.get_mp_list()
    exams = mp_parser.parse_mp_xml_data(mp_files)

    # Instantiate the 'coord_calculator' object and pass it the 'exams' mp data to find the mp_stim loci coordinates
    coord_calculator = MicroperimetryCoordinateCalculator(exams)
    exams_with_coords = coord_calculator.calculate_stim_coordinates()

    # Transform MP still image to OCT SLO using Retinalysis-registration
    # https://github.com/Eyened/retinalysis-registration
    registrator = FundusRegistrator(exams_with_coords, OCT_DIR, run_dir, aavb_font, timestamp)

    oct_files = registrator.get_oct_list()

    mp_oct_pairs = registrator.match_oct_with_mp(oct_files)

    # identify matches for debugging
    for pair in mp_oct_pairs:
        print(pair['patient_id'], pair['exam_id'], pair['eye'], pair['timepoint'], '->', os.path.basename(pair['slo_path']))

    overlay_renderer = FundusOverlayRenderer(exams_with_coords, DB_COLOUR_VALUES, MP_DIR, run_dir, timestamp, AAVB_FONT, locus_rad_on_slo)

    overlay_renderer.draw_mp_data_to_maia_scan()
    registered_pairs = registrator.mp_oct_fundus_registration(mp_oct_pairs)
    thickness_mapper = OctThicknessMapper(registered_pairs, EZ_LUT, RPE_LUT, aavb_font)
    thickness_mapper.get_pixel_thickness_values()

    # EZ-loss outline on each SLO (thickness maps must line up with the SLO) - set the clean mask flag to True
    # if the helper function should be used on the raw contour overlays (keep False for abs raw images)
    thickness_mapper.raw_layer_loss_maps_to_slo()
    thickness_mapper.overlay_rgb_maps()

    overlay_renderer.overlay_thickness_maps_to_oct(registered_pairs)
    overlay_renderer.overlay_transformed_stim_ellipses_to_oct(registered_pairs)

    sf_analysis = StructureFunctionAnalysis(registered_pairs, timestamp, SLO_PX_PER_DEG, run_dir, aavb_font, locus_rad_on_slo, EOS_DIR)
    sf_analysis.measure_thickness_at_stimulus_loci()

    sf_perilesion_ez = sf_analysis.perilesion_function_mapping(retinal_layer='ez_thickness_map')
    sf_perilesion_rpe = sf_analysis.perilesion_function_mapping(retinal_layer='rpe_thickness_map')
    sf_analysis.create_interpolated_kriged_sensitivity_and_confidence_maps()
    sf_analysis.plot_visits_per_eye()

    sf_data = _create_sf_data_table(registered_pairs)
    sf_analysis.edge_of_scotoma_vs_perilesion(sf_data)
    _save_csv(sf_data, run_dir, 'structure_function_data')

    # Create CSV with a row per visit per ret layer - mean ± SD of distance and sensitivity
    perilesion_summaries = [{'patient_id': scan['patient_id'], 'exam_id': scan['exam_id'], 'eye': scan['eye'],
                             'timepoint': scan['timepoint'], 'layer': layer, **scan[f'{layer.lower()}_perilesion_visit_summary']}
                            for scan in registered_pairs for layer in ('EZ', 'RPE')]

    _save_csv(perilesion_summaries, run_dir, 'perilesion_summary')

    # Run stats at end. Instantiate a sf_stats object
    sf_stats = StructureFunctionStatistics(sf_data, timestamp, run_dir)

    print('sf_data rows:', len(sf_data), '// EZ perilesion rows:', len(sf_perilesion_ez), '// RPE perilesion rows:', len(sf_perilesion_rpe))
    print('sf_data keys:', list(sf_data[0].keys()) if sf_data else 'EMPTY')

    # Structure-function plots: sensitivity vs thickness under each stimulus (all loci)
    sf_stats.sensitivity_linear_mixed_model_and_plot(predictor_cols=['ez_thickness_um'], plot_type="scatter", zero_neg_mp_responses=False, plot_name=f"EZ loss-only")
    sf_stats.sensitivity_linear_mixed_model_and_plot(predictor_cols=['rpe_thickness_um'], plot_type="scatter", zero_neg_mp_responses=False, plot_name=f"RPE loss-only")
    sf_stats.sensitivity_linear_mixed_model_and_plot(plot_type="scatter", zero_neg_mp_responses=False, plot_name=f"EZ and RPE combined")

    # Perilesion gradient: does sensitivity increase with distance from the lesion border?
    sf_stats.sensitivity_linear_mixed_model_and_plot(rows=sf_perilesion_ez, predictor_cols=['dist_deg'], plot_type="scatter", zero_neg_mp_responses=False, plot_name="EZ perilesion gradient")
    sf_stats.sensitivity_linear_mixed_model_and_plot(rows=sf_perilesion_rpe, predictor_cols=['dist_deg'], plot_type="scatter", zero_neg_mp_responses=False, plot_name="RPE perilesion gradient")

    # perilesion over time: does sensitivity at the border change across visits?
    sf_stats.sensitivity_linear_mixed_model_and_plot(rows=sf_perilesion_ez, predictor_cols=['months'], plot_type="box", zero_neg_mp_responses=False, adjust_for_visit=False, plot_name="EZ perilesion over time")
    sf_stats.sensitivity_linear_mixed_model_and_plot(rows=sf_perilesion_rpe, predictor_cols=['months'], plot_type="box", zero_neg_mp_responses=False, adjust_for_visit=False, plot_name="RPE perilesion over time")

    # Bland-Altman to measure agreement between sensitivities
    sf_stats.sensitivity_per_visit_bland_altman(colour=(AAVB_LITGRN,AAVB_DRKGRN), method='both')

if __name__ == "__main__":
    main()
