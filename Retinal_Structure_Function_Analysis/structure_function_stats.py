import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from mp_oct_enums_helpers import AAVB_DRKGRN

class StructureFunctionStatistics:
    def __init__(self, sf_data, timestamp, output_dir):
        self.sf_data = sf_data
        self.timestamp = timestamp
        self.output_dir = output_dir

    # linear regression models are too crude for the dataset, run LMM on the sf_dict data obtained from direct sf measurements
    def sf_linear_mixed_model_fitting(self, adjust_for_timepoint=True,
                                      thickness_cols=('ez_thickness_at_loci', 'rpe_thickness_at_loci'),
                                      zero_neg_mp_responses=None,
                                      plot_name=None,
                                      ):
        save_dir = os.path.join(self.output_dir, f"LMM_plots_{self.timestamp}")
        os.makedirs(save_dir, exist_ok=True)

        df = pd.DataFrame(self.sf_data)

        # If True, negative mp responses are set to 0 dB as -1dB not meaningful. If False, points removed from dataframe
        if zero_neg_mp_responses:
            df['sensitivity_db'] = df['sensitivity_db'].clip(lower=0)
        else:
            df = df[df['sensitivity_db'] >= 0]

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

        labels = {'direct_ez_mean_thickness': 'EZ–>RPE thickness (µm)',
                  'direct_rpe_mean_thickness': 'RPE–>BM thickness (µm)'}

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

            # negative responses (excluded from the fit), these are found along the bottom of the plot
            plot = sns.scatterplot(x=neg_mp_responses_df[col], y=-2, marker='X', color='grey', s=25, ax=ax)
            p = result.pvalues[col]
            ax.set(title=f"{plot_name}: {b:+.2f} dB/µm " + ("(p<0.001)" if p < 0.001 else f"(p={p:.3f})"),
                   xlabel=labels.get(col, col), ylabel='Sensitivity (dB), adjusted')

        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, f"{'_'.join(thickness_cols)}_sf_lmm_plot_{self.timestamp}.png"), dpi=300)
        plt.close(fig)
