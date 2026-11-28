# External-feature LSTM selection

Selected candidate: **macro_drivers**.

Inputs: gold_ret_1_observed, gold_ret_5, gold_ret_20, gold_vol_20, gold_missing, yield10_chg_5, yield10_chg_20, yield_spread, dxy_ret_20, dxy_age_days, cpi_yoy, cpi_mom, fed_chg_20.

Mean inner checkpoint relative MAE: 1.017036; gold-only: 1.014744; persistence: 1.000000.

Beats gold-only on inner score: False. Beats persistence on inner score: False.

Selection uses equally weighted inner blocks and mean seed log-return predictions. Only external candidates are eligible; ties within 0.001 prefer fewer declared columns. Outer scores do not enter ranking. Seed and block variation are descriptive, not statistical significance. Final refit has no fresh untouched-test result.

## Outer checkpoint scores

~~~text
fold  role       candidate     
cv_1  reference  gold_only         1.017758
                 persistence       1.000000
      selected   market_risk       1.091895
cv_2  reference  gold_only         1.007294
                 persistence       1.000000
      selected   broad_external    1.012365
cv_3  reference  gold_only         1.032878
                 persistence       1.000000
      selected   macro_drivers     0.987789
~~~

Historical macro vintages are unavailable; publication dates are assumed. Dollar data is monthly. Future dates follow weekdays, not exchange holidays.

## Paired outer error improvements (positive is better)

~~~text
      relative_mae_improvement_vs_gold_only  relative_mae_improvement_vs_persistence
fold                                                                                
cv_1                              -0.074137                                -0.091895
cv_2                              -0.005071                                -0.012365
cv_3                               0.045089                                 0.012211
~~~

Seed variability is saved in inner_seed_variability.csv; paired per-lead comparisons are saved in outer_paired_comparisons.csv.
