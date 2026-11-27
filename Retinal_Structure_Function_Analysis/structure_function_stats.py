import os
import pandas as pd
import seaborn as sns
from scipy import stats
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from data_enums_helpers import AAVB_DRKGRN

class StructureFunctionStatistics:
    def __init__(self, sf_data, timestamp, output_dir):
        self.sf_data = sf_data
        self.timestamp = timestamp
        self.output_dir = output_dir

    # linear regression models are too crude for the dataset, run LMM on the sf_dict data obtained from direct sf measurements
    def sf_linear_mixed_model_fitting(self, adjust_for_timepoint=True,
                                      thickness_cols=('ez_thickness_um', 'rpe_thickness_um'),
                                      zero_neg_mp_responses=True,
                                      plot_name=None,
                                      ):
        save_dir = os.path.join(self.output_dir, f"LMM_plots_{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

        df = pd.DataFrame(self.sf_data)

        # If True, negative mp responses are set to 0 dB as -1dB not meaningful. If False, points removed from dataframe
        if zero_neg_mp_responses:
            df['sensitivity_db'] = df['sensitivity_db'].clip(lower=0)
        else:
            df = df[df['sensitivity_db'] >= 0].copy()

        # keep stimuli with a thickness for every layer in the model (drops points outside the OCT scan)
        df = df.dropna(subset=list(thickness_cols))

        # fixed effects: each layer's thickness, optionally adjusted for timepoint/visit
        formula = 'sensitivity_db ~ ' + ' + '.join(thickness_cols)
        if adjust_for_timepoint:
            formula += ' + C(timepoint)'

        n_eyes = df[['patient_id', 'eye']].drop_duplicates().shape[0]

        if n_eyes > 1:
            # several eyes: random intercept per eye, plus a variance component for each stim_id location within an eye
            df['eye_id'] = df['patient_id'].astype(str) + '_' + df['eye'].astype(str)
            model = smf.mixedlm(formula, df, groups=df['eye_id'], vc_formula={'stimulus_id': '0 + C(stimulus_id)'})
        else:
            # one eye: random intercept per test stim_id, since each stim_id location is retested at every timepoint
            model = smf.mixedlm(formula, df, groups=df['stimulus_id'])

        result = model.fit(reml=True)
        print(
            f"n={len(df)} observations, {n_eyes} eye(s), {df['stimulus_id'].nunique()} locations, neg. mp values adj.: {zero_neg_mp_responses}")
        print(result.summary())

        labels = {'ez_thickness_um': 'EZ–>RPE thickness (µm)',
                  'rpe_thickness_um': 'RPE–>BM thickness (µm)'}

        neg_mp_responses_df = pd.DataFrame(self.sf_data).query('sensitivity_db < 0')

        fig, axes = plt.subplots(1, len(thickness_cols), figsize=(5.5 * len(thickness_cols), 4.5), sharey=True,
                                 squeeze=False)

        for ax, col in zip(axes[0], thickness_cols):
            b = result.fe_params[col]
            # partial residuals: each point with the other layer, timepoint and stim_id effects removed (on the dB scale)
            df['adjusted_db'] = result.resid + b * df[col] + (df['sensitivity_db'].mean() - b * df[col].mean())

            # scatter + fitted line + 95% CI; units = resamples whole stim_id locations, so the band accounts for repeated measures
            sns.regplot(data=df, x=col, y='adjusted_db', units='stimulus_id', ax=ax, color=AAVB_DRKGRN,
                        scatter_kws={'s': 15, 'alpha': 0.5}, line_kws={'color': 'black'})
            band = ax.collections[-1]
            band.set_facecolor(AAVB_DRKGRN)
            band.set_alpha(0.2)

            # only show the not-seen points as X's when they were actually dropped from the fit
            if not zero_neg_mp_responses:
                sns.scatterplot(x=neg_mp_responses_df[col], y=-2, marker='X', color='grey', s=25, ax=ax)

            p = result.pvalues[col]
            ax.set(title=f"{plot_name}: {b:+.2f} dB/µm " + ("(p<0.001)" if p < 0.001 else f"(p={p:.3f})"),
                   xlabel=labels.get(col, col), ylabel='Sensitivity (dB), adjusted')

        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"{plot_name}_neg-zeroed-{zero_neg_mp_responses}_{self.timestamp}.png"), dpi=300)
        plt.close(fig)

    @staticmethod
    def plot_distance_vs_sensitivity(perilesion_data, layer=None):
        # sensitivity (dB) against distance from the loss border (deg) for each visit, with a linear fit
        timepoints = list(dict.fromkeys(stim['timepoint'] for stim in perilesion_data))

        fig, axes = plt.subplots(1, len(timepoints), figsize=(4 * len(timepoints), 4), sharey=True, squeeze=False)
        for ax, timepoint in zip(axes[0], timepoints):
            visit = [stim for stim in perilesion_data if stim['timepoint'] == timepoint]
            x = np.array([stim['dist_deg'] for stim in visit])
            y = np.array([max(stim['sensitivity_db'], 0) for stim in visit])

            ax.scatter(x, y, s=15, alpha=0.6)
            if len(x) >= 3:
                fit = stats.linregress(x, y)
                ax.plot(np.sort(x), fit.slope * np.sort(x) + fit.intercept, color='black')
                ax.set_title(f"{timepoint}: {fit.slope:+.2f} dB/°, r = {fit.rvalue:.2f}, n = {len(x)}")
            else:
                ax.set_title(f"{timepoint}: n = {len(x)}")
            ax.axvline(0, color='red', linestyle='--', linewidth=1)
            ax.set_xlabel(f'Distance from border of {layer} lesion (°)')

        axes[0][0].set_ylabel('Sensitivity (dB)')
        plt.tight_layout()
        plt.show()