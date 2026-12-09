import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from data_enums_helpers import AAVB_DRKGRN, LMM_PREDICTOR_LABELS, _p_text, _save_fig, STATS_DIR, MP_FOLDER_KEYS
import statsmodels.formula.api as smf
import pingouin as pg

class StructureFunctionStatistics:
    def __init__(self, sf_data, timestamp, output_dir):
        self.sf_data = sf_data
        self.timestamp = timestamp
        self.output_dir = output_dir

    # linear regression models are too crude for the dataset, run LMM on the sf_dict data obtained from direct sf measurements
    def sensitivity_linear_mixed_model_and_plot(self, adjust_for_visit=True,
                                                predictor_cols=('ez_thickness_um', 'rpe_thickness_um'),
                                                plot_type=None,
                                                zero_neg_mp_responses=False,
                                                plot_name=None,
                                                rows=None):

        all_rows = pd.DataFrame(self.sf_data if rows is None else rows)

        # Convert the written Month visit to a number, where Baseline/Screening = 0, Month6 = 6
        all_rows['months'] = all_rows['timepoint'].str.extract(r'(\d+)')[0].fillna(0).astype(int)
        not_seen = all_rows[all_rows['sensitivity_db'] < 0]

        # If True, negative mp responses are set to 0 dB -- not sure if -1dB has any value! Can set to false if so
        if zero_neg_mp_responses:
            df = all_rows.assign(sensitivity_db=all_rows['sensitivity_db'].clip(lower=0))
        else:
            df = all_rows[all_rows['sensitivity_db'] >= 0]
        df = df.dropna(subset=list(predictor_cols)).copy()

        formula = 'sensitivity_db ~ ' + ' + '.join(predictor_cols) + (' + C(timepoint)' if adjust_for_visit else '')

        # Ed's stats notes:
        # Repeated measures: each locus (a single stimulus position in one eye) is retested at every visit

        # Generate an eye_id as a combination of patient and eye side. Locus is the stim_id of that new eye_id
        df['eye_id'] = df['patient_id'].astype(str) + '_' + df['eye'].astype(str)
        df['locus'] = df['eye_id'] + '_' + df['stimulus_id'].astype(str)
        n_eyes = df['eye_id'].nunique()

        model = smf.mixedlm(formula, df, groups=df['locus'])

        result = model.fit(reml=True)

        print(f"{formula}\nn={len(df)} observations, {n_eyes} eye(s), {df['locus'].nunique()} mp loci")
        print(result.summary())

        # Plot the correct plot style based on the kwarg setting
        if plot_type == "scatter":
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

                # 'not-seen' points as grey X's along the bottom, only when they were dropped from the fit - i.e. False
                if not zero_neg_mp_responses:
                    ax.scatter(not_seen[col], np.full(len(not_seen), -2), marker='X', color='grey', s=25)

                # what each point has had removed. For the inset: the other predictors, visit (if used) and each locus's own level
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

        elif plot_type == "box":
            visits = [v for v in MP_FOLDER_KEYS.values() if v in set(df['timepoint'])]
            data = [df.loc[df['timepoint'] == v, 'sensitivity_db'].to_numpy() for v in visits]

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.boxplot(data, positions=range(len(visits)), widths=0.5, showfliers=False, medianprops=dict(color='black', linewidth=2))
            jitter = 0.15

            rng = np.random.default_rng(0)

            for i, d in enumerate(data):
                ax.scatter(i + rng.uniform(-jitter, jitter, len(d)), d, s=8, alpha=0.4, color=AAVB_DRKGRN, zorder=3)

            # Visit names on the ticks with n per visit and not seen, when they were dropped from the fit)
            n_not_seen = not_seen.groupby('timepoint').size()
            ax.set_xticks(range(len(visits)))
            ax.set_xticklabels([f"{v}\nn={len(d)}" + ('' if zero_neg_mp_responses else f", not seen={n_not_seen.get(v, 0)}")
                                for v, d in zip(visits, data)], fontsize=8)

            ax.grid(alpha=0.15, color='black')
            ax.set(title=plot_name, xlabel="Visit", ylabel='Sensitivity (dB)')
        else:
            raise ValueError(f"Unknown plot type: {plot_type}. Please set to either box or scatter")

        _save_fig(fig, self.output_dir, STATS_DIR, f"LMM_{plot_name}_neg-zeroed-{zero_neg_mp_responses}")
        return result
    #
    # def sensitivity_per_visit_bland_altman(self, colour, method=None):
    #     df = pd.DataFrame(self.sf_data)
    #     df = df[df['eos_sensitivity_db'].notna() & (df['sensitivity_db'] >= 0) & (df['eos_sensitivity_db'] >= 0)]
    #
    #     # One panel per visit, study order, shared axes so bias/LoA compare across visits
    #     visits = [v for v in MP_FOLDER_KEYS.values() if v in set(df['timepoint'])]
    #
    #     raw = pd.DataFrame(self.sf_data)
    #     print('rows:', len(raw), '| has eos column:', 'eos_sensitivity_db' in raw)
    #     print('eos present:', raw['eos_sensitivity_db'].notna().sum() if 'eos_sensitivity_db' in raw else 'no column')
    #     print('timepoints in sf_data:', raw['timepoint'].unique())
    #     print('rows after filter:', len(df))
    #
    #     fig, axes = plt.subplots(1, len(visits), figsize=(4.5 * len(visits), 4.5), sharex=True, sharey=True, squeeze=False)
    #
    #     for ax, visit in zip(axes[0], visits):
    #         d = df[df['timepoint'] == visit]
    #         pg.plot_blandaltman(x=d['sensitivity_db'], y=d['eos_sensitivity_db'], color=colour[0],
    #                             edgecolor='white', s=40, alpha=0.6, annotate=False, ax=ax)
    #
    #         lower, bias, upper = sorted(ax.lines, key=lambda line: line.get_ydata()[0])
    #         ax.axhline(0, color='black', linestyle=':', linewidth=1)
    #         bias.set_color('darkgreen'); upper.set_color('green'); lower.set_color('green')
    #
    #         if ax.patches:
    #             lower_ci, bias_ci, upper_ci = sorted(ax.patches, key=lambda p: p.get_window_extent().y0)
    #             bias_ci.set_facecolor(colour[1]); upper_ci.set_facecolor(colour[0]); lower_ci.set_facecolor(colour[0])
    #
    #         box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
    #         ax.text(0.03, 0.97, f"n={len(d)} loci, {d['eye_id'].nunique() if 'eye_id' in d else d[['patient_id', 'eye']].drop_duplicates().shape[0]} eyes\n"
    #                             f"Bias {bias.get_ydata()[0]:+.2f} dB\n"
    #                             f"LoA {lower.get_ydata()[0]:+.2f} to {upper.get_ydata()[0]:+.2f} dB",
    #                 transform=ax.transAxes, va='top', ha='left', fontsize=8, bbox=box)
    #
    #         ax.set_title(visit)
    #         ax.set_xlabel(f'Mean of {method} sensitivities (dB)')
    #         ax.set_ylabel('')
    #     axes[0][0].set_ylabel('Perilesional − EoS sensitivity (dB)')
    #
    #     fig.suptitle('Bland-Altman - Perilesional vs EoS methods')
    #     fig.tight_layout()
    #
    #     _save_fig(fig, self.output_dir, RESULTS_DIR, "Bland-Altman - Perilesional vs EoS methods by visit")

    def sensitivity_per_visit_bland_altman(self, colour=None, method='both'):
        df = pd.DataFrame(self.sf_data)

        if 'eos_sensitivity_db' not in df:
            print('Bland-Altman: no eos_sensitivity_db column in sf_data -- run edge_of_scotoma_vs_perilesion first')
            return None

        # Keep loci where both methods have a real dB value (not seen = -1 left out)
        df = df[df['eos_sensitivity_db'].notna() & (df['sensitivity_db'] >= 0) & (df['eos_sensitivity_db'] >= 0)]

        # One panel per visit, study order, shared axes so bias/LoA compare across visits
        visits = [v for v in MP_FOLDER_KEYS.values() if v in set(df['timepoint'])]
        if not visits:
            print(f"Bland-Altman: no rows with both sensitivities -- skipped (rows after filter: {len(df)})")
            return None

        fig, axes = plt.subplots(1, len(visits), figsize=(4.5 * len(visits), 4.5), sharex=True, sharey=True,
                                 squeeze=False)

        for ax, visit in zip(axes[0], visits):
            d = df[df['timepoint'] == visit]
            pg.plot_blandaltman(x=d['sensitivity_db'], y=d['eos_sensitivity_db'], color=colour[0],
                                edgecolor='white', s=40, alpha=0.6, annotate=False, ax=ax)

            diff = d['sensitivity_db'] - d['eos_sensitivity_db']
            bias_db, sd_db = diff.mean(), diff.std(ddof=1)
            lower_db, upper_db = bias_db - 1.96 * sd_db, bias_db + 1.96 * sd_db

            for line in ax.lines:
                y0 = line.get_ydata()[0]
                if np.isclose(y0, bias_db):
                    line.set_color('darkgreen')
                elif np.isclose(y0, upper_db) or np.isclose(y0, lower_db):
                    line.set_color('green')
                elif np.isclose(y0, 0):
                    line.set(color='black', linestyle=':', linewidth=1)

            # CI bands, only if this pingouin version draws them
            if ax.patches:
                lower_ci, bias_ci, upper_ci = sorted(ax.patches, key=lambda p: p.get_window_extent().y0)
                bias_ci.set_facecolor(colour[1])
                upper_ci.set_facecolor(colour[1])
                lower_ci.set_facecolor(colour[1])

            n_eyes = d[['patient_id', 'eye']].drop_duplicates().shape[0]
            box = dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3')
            ax.text(0.03, 0.97,
                    f"n={len(d)} loci, {n_eyes} eyes\n"
                    f"Bias {bias_db:+.2f} dB\n"
                    f"LoA {lower_db:+.2f} to {upper_db:+.2f} dB",
                    transform=ax.transAxes, va='top', ha='left', fontsize=8, bbox=box)

            ax.set_title(visit)
            ax.set_xlabel(f'Mean of {method} sensitivities (dB)')
            ax.set_ylabel('')
        axes[0][0].set_ylabel('Perilesional − EoS sensitivity (dB)')

        fig.suptitle('Bland-Altman - Perilesional vs EoS methods')
        fig.tight_layout()

        _save_fig(fig, self.output_dir, STATS_DIR, "Bland-Altman - Perilesional vs EoS methods by visit")
        return fig
