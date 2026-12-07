import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from data_enums_helpers import AAVB_DRKGRN, _fit_lmm, LMM_PREDICTOR_LABELS, _p_text, _save_fig, RESULTS_DIR

class StructureFunctionStatistics:
    def __init__(self, sf_data, timestamp, output_dir):
        self.sf_data = sf_data
        self.timestamp = timestamp
        self.output_dir = output_dir

    # linear regression models are too crude for the dataset, run LMM on the sf_dict data obtained from direct sf measurements
    def sensitivity_linear_mixed_model(self, adjust_for_visit=True,
                                       predictor_cols=('ez_thickness_um', 'rpe_thickness_um'),
                                       zero_neg_mp_responses=True,
                                       plot_name=None,
                                       rows=None):

        plot_name = plot_name or ' + '.join(predictor_cols)

        all_rows = pd.DataFrame(self.sf_data if rows is None else rows)
        # Convert the written Month visit to a number, where Baseline = 0, Month6 = 6
        all_rows['months'] = all_rows['timepoint'].str.extract(r'(\d+)')[0].fillna(0).astype(int)
        not_seen = all_rows[all_rows['sensitivity_db'] < 0]

        # If True, negative mp responses are set to 0 dB -- not sure if -1dB has any value! Can set to false if so
        if zero_neg_mp_responses:
            df = all_rows.assign(sensitivity_db=all_rows['sensitivity_db'].clip(lower=0))
        else:
            df = all_rows[all_rows['sensitivity_db'] >= 0]
        df = df.dropna(subset=list(predictor_cols)).copy()

        formula = 'Outcome: sensitivity_db ~ ' + ' + '.join(predictor_cols) + (' + C(timepoint)' if adjust_for_visit else '')
        result = _fit_lmm(df, formula)

        fig, axes = plt.subplots(1, len(predictor_cols), figsize=(5.5 * len(predictor_cols), 4.5), sharey=True, squeeze=False)

        for ax, col in zip(axes[0], predictor_cols):
            slope, p_value = result.fe_params[col], result.pvalues[col]
            label, unit = LMM_PREDICTOR_LABELS.get(col, (col, 'dB/unit'))

            # Partial residuals: each point with the other predictors, visit and locus effects removed (on the dB scale)
            df['adjusted_db'] = result.resid + slope * df[col] + (df['sensitivity_db'].mean() - slope * df[col].mean())

            # Scatter + fitted line + 95% CI. Units='locus' resamples whole loci, so the band allows for repeated measures
            sns.regplot(data=df, x=col, y='adjusted_db', units='locus', ax=ax, color=AAVB_DRKGRN,
                        scatter_kws={'s': 15, 'alpha': 0.5}, line_kws={'color': 'black'})
            ax.collections[-1].set(facecolor=AAVB_DRKGRN, alpha=0.25)

            # 'not-seen' points as grey X's along the bottom, only when they were dropped from the fit
            if not zero_neg_mp_responses:
                ax.scatter(not_seen[col], np.full(len(not_seen), -2), marker='X', color='grey', s=25)

            # what each point has had removed, for the inset: the other predictors, visit (if used), and each locus's own level
            adjusted_for = [LMM_PREDICTOR_LABELS.get(c, (c,))[0].split(' (')[0] for c in predictor_cols if c != col]
            adjusted_for += ['visit'] if adjust_for_visit else []
            adjusted_for += ['locus']

            box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
            ax.text(0.03, 0.97,
                    f"Slope: {slope:+.2f} {unit} {_p_text(p_value)}\n"
                    f"n={len(df)} observations, {df['locus'].nunique()} loci\n"
                    f"Adjusted for: {', '.join(adjusted_for)}\n"
                    f"Negative recordings set to 0 dB: {zero_neg_mp_responses}",
                    transform=ax.transAxes, va='top', ha='left', fontsize=8, bbox=box)
            ax.grid(alpha=0.15, color='black')
            ax.set(title=plot_name, xlabel=label, ylabel='Adjusted sensitivity (dB)')

        _save_fig(fig, self.output_dir, RESULTS_DIR, f"LMM_{plot_name}_neg-zeroed-{zero_neg_mp_responses}")

        return result
