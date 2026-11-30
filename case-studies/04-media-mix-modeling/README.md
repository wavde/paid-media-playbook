# Case 04: Media mix modeling

**Methods:** MAP (numpy/scipy, Nelder-Mead) and Bayesian (PyMC) MMM with
geometric adstock + Hill saturation.
**Question:** *Given two years of weekly spend across SEM, display, video,
brand and email and a trials outcome, what is the incremental ROAS curve for
each channel and how confident are we?*

## TL;DR

On a simulated 104-week panel with known ground-truth ROAS, decay and
half-saturation per channel, the **MAP fit recovers R² ≈ 0.70** and correctly
orders the largest and smallest channels by response coefficient.  It does
not recover the individual decay/half-saturation parameters precisely, and
its brand fit is degenerate (half-saturation ≈ 0).  That is exactly the
identification failure this case study is designed to expose.
The **Bayesian fit** only partly makes that failure legible.  Its HDIs are
wide for brand and email, and they cover the truth.  But it is confidently
wrong elsewhere: display's decay piles up at 0.996 against a true 0.55, and
the SEM, display and video beta HDIs all exclude the true value.

Shipping both is the point.  MAP is fast, inspectable and answers the "what's
my number" question; Bayesian shows where the uncertainty is wide.  Putting
both next to the truth shows that neither recovers this DGP on its own.

## Business framing

When geo lift and conversion-lift tests aren't feasible (national always-on
campaigns, non-clickable inventory, or channels where the holdout cost is
prohibitive), MMM is the workhorse.  It regresses an outcome (trials, revenue,
activations) on a set of weekly channel spend series through two transforms
that encode the physics of advertising:

1. **Adstock** (carryover): this week's media has effect next week too.
2. **Saturation** (diminishing returns): the 10th million in spend doesn't
   produce the same incremental lift as the first.

A well-specified MMM produces:

- Channel ROAS (incremental outcome per $).
- Marginal-spend curves that tell the planner *where the next dollar should go*.
- A "base" that captures trend + seasonality + halo from owned/earned media.

A poorly specified MMM produces a confident wrong answer.  The case study
includes the common identification failures and how the Bayesian fit exposes
them.

## Model

Weekly outcome $y_t$:

$$y_t = \alpha + \beta_T \cdot \text{trend}_t + \beta_S \cdot \text{season}_t + \sum_c \beta_c \cdot \text{Hill}\bigl(\text{Adstock}(x_{c,t};\lambda_c);\ k_c, s=1.4\bigr) \cdot \bar x_c + \varepsilon_t$$

where
- $\text{Adstock}(x;\lambda) = (1-\lambda) \sum_{\tau=0}^{\infty} \lambda^\tau x_{t-\tau}$,
- $\text{Hill}(a;k,s) = a^s / (k^s + a^s)$,
- $\bar x_c$ is the channel mean spend (a scale anchor so $\beta_c$ is
  interpretable as "trials per steady-state saturated dollar").

The $\beta_c$ is the number you want: the steady-state incremental trials per
$ of spend at this channel's running scale.

### MAP fit (numpy/scipy)

`mmm_map.fit_mmm_map` stacks $(\lambda_c, k_c, \beta_c)$ for each channel plus
base terms into one parameter vector and minimises squared residuals with
Nelder-Mead.  Decay is passed through a logit, half-sat through a log so the
optimizer operates on an unconstrained space.

### Bayesian fit (PyMC)

`mmm_bayes.fit_mmm_bayes` uses weakly informative priors:

| Parameter | Prior |
|---|---|
| $\lambda_c$ | Beta(2, 2) |
| $k_c$ | HalfNormal(mean channel spend) |
| $\beta_c$ | HalfNormal(0.05), non-negative response |
| $\alpha$ | Normal(ȳ, 1000) |
| $\sigma$ | HalfNormal(σ̂ of $y$) |

Non-negative priors on $\beta_c$ enforce the sign constraint (channels can't
have negative incremental contribution); the diffuse priors on $k_c$ and
$\lambda_c$ let the data speak.

## Reproduce

```bash
cd case-studies/04-media-mix-modeling
python src/run.py                                  # MAP only
pip install -r ../../requirements-mmm.txt           # add PyMC (pinned versions)
python src/run.py                                  # MAP + Bayesian
```

Without a C++ compiler (for example Windows without g++), PyTensor's default
backend fails on this model.  Set `PYTENSOR_FLAGS=mode=NUMBA` first; numba
is in `requirements-mmm.txt`.  The Bayesian results below came from that
setup and took about 4-5 minutes.  They were identical across two runs.

Expected output (MAP, seed 0):

```
Panel: 104 weeks x 5 channels
MAP fit R² = 0.700

channel  true_decay  fit_decay  true_halfsat  fit_halfsat  true_roas_shape_scale  fit_beta  mean_spend
    sem        0.30       0.47      120000.0     562625.0                  0.050    0.1380    135064.0
display        0.55       0.47      120000.0     214831.0                  0.018    0.0165    103593.0
  video        0.70       0.47      250000.0     681098.0                  0.028    0.0582     72283.0
  brand        0.60       0.42       60000.0          0.0                  0.035    0.0254     61730.0
  email        0.20       0.54       10000.0       7708.0                  0.080    0.1900      9699.0
```

**Read this carefully.**  R² is 0.70, which is respectable.  But the individual
parameters are substantially off: SEM's fitted half-saturation is 4.7× the
truth; video's is 2.7×.  Decay estimates compress toward a single value
(~0.47) regardless of the true decay.  No channel lands near the truth on
all three parameters.  A few single numbers come close: display's beta
(0.0165 vs 0.018) and email's half-saturation (7,708 vs 10,000).  Email's
decay (0.54 vs 0.20) and beta (0.19 vs 0.08) are both far off.

Brand's half-saturation of 0.0 is not a rounding artifact.  The fit drives it
to about 5e-12, so brand's saturation is 1 in every week and its
contribution is a constant 1,567 trials a week.  A constant can't be told
apart from the intercept, so the MAP fit learns nothing about brand from
brand's spend.  Its brand beta (0.0254) is just a slice of the baseline.

This is the adstock-vs-saturation identification problem in action: Nelder-
Mead finds a point in parameter space with low squared error, but that point
does not coincide with the ground truth because multiple parameter
combinations produce similar fits.  The MAP "answer" is a local minimum of the
likelihood.  A Bayesian fit can show how many other parameter values fit
about as well, though on this panel it only partly does (next section).

## What the Bayesian fit earns

Expected Bayesian output (seed 0, 2 chains x 500 draws after 500 tuning
steps; 94% HDIs).  PyMC reports one divergence and an r-hat above 1.01 for
some parameters, so treat these as a demo-length run, not a converged one:

```
channel  roas_post_mean  roas_hdi_low  roas_hdi_high
    sem        0.032607      0.020662       0.047528
display        0.066169      0.034232       0.101686
  video        0.005762      0.004279       0.007301
  brand        0.019425      0.003676       0.043606
  email        0.023824      0.000012       0.057641

                       mean     hdi_3%     hdi_97%  r_hat
decay_sem             0.434      0.374       0.504   1.00
halfsat_sem      146730.418  59212.795  243211.905   1.00
beta_sem              0.066      0.057       0.082   1.00
decay_display         0.996      0.992       0.999   1.00
halfsat_display   73556.848  13125.368  143857.330   1.00
beta_display          0.105      0.059       0.148   1.00
decay_video           0.697      0.629       0.767   1.02
halfsat_video    137706.831  80452.119  199990.322   1.00
beta_video            0.020      0.013       0.026   1.00
decay_brand           0.494      0.298       0.693   1.00
halfsat_brand     58275.159   9322.608  126168.912   1.00
beta_brand            0.033      0.014       0.058   1.00
decay_email           0.436      0.100       0.765   1.00
halfsat_email      9208.049     29.993   19321.068   1.00
beta_email            0.042      0.000       0.092   1.00

     sem  corr(decay, halfsat) = +0.10  corr(halfsat, beta) = +0.46
 display  corr(decay, halfsat) = -0.92  corr(halfsat, beta) = +0.36
   video  corr(decay, halfsat) = +0.05  corr(halfsat, beta) = +0.80
   brand  corr(decay, halfsat) = +0.06  corr(halfsat, beta) = -0.13
   email  corr(decay, halfsat) = -0.02  corr(halfsat, beta) = +0.11
```

On this DGP, MAP's R² of 0.70 is deceptive: the fit is numerically reasonable
but the underlying parameters are badly recovered (see the MAP table).  The
posterior is honest about some of that and not about the rest:

- **Brand**: this is where the Bayesian fit earns its keep.  MAP's brand fit
  is degenerate (see above).  The posterior covers the truth on all three
  parameters, with wide HDIs: decay [0.30, 0.69] vs 0.60, half-saturation
  [9k, 126k] vs 60k, beta [0.014, 0.058] vs 0.035.
- **Email**: wide everywhere.  The HDIs cover the truth but say little:
  beta [0.000, 0.092] vs 0.080, half-saturation [30, 19k] vs 10k.  MAP's
  email beta (0.19) sits outside the HDI.
- **Video**: bursty.  Each week has a 40% chance of video spend, and with
  seed 0, 72 of 104 weeks (69%) have zero spend.  Even so, the posterior is
  narrow, not wide: beta [0.013, 0.026], just below the true 0.028.  Decay
  [0.63, 0.77] covers the true 0.70, but half-saturation [80k, 200k] misses
  the true 250k.
- **SEM**: half-saturation [59k, 243k] covers the true 120k, but decay
  [0.37, 0.50] and beta [0.057, 0.082] both exclude the truth (0.30, 0.050).
- **Display**: confidently wrong.  Decay piles up near 1 (0.996, HDI
  [0.992, 0.999]) against a true 0.55, and beta is 0.105 [0.059, 0.148]
  against a true 0.018.  The posterior makes display the highest-beta channel
  when it is the lowest in the truth.

The rule: a wide HDI is a warning, but a narrow one is not a guarantee.  Here
three of five channels have narrow HDIs that miss the truth.  Do not build
budget plans on either fit alone.  Demand a holdout or a geo test (case 01).

## The identification problem (and how to spot it)

Adstock and saturation can trade off against each other in the likelihood:

- High decay + low half-sat = "carryover saturates quickly"
- Low decay + high half-sat = "no carryover but drops on high-spend weeks"

Both can produce similar fits.  In a posterior this shows up as a strong
correlation (a banana-shaped marginal) between $\lambda_c$ and $k_c$.  On
this panel only display shows it: decay and half-saturation correlate at
-0.92, while the other channels sit within ±0.10.  Video's trade-off is
between half-saturation and beta instead (+0.80).  If you see a correlation
like that, it means the *data* can't tell the stories apart; your priors are
doing the work.  Call it out in the memo.

## When MMM is the right tool

| Scenario | Good fit? |
|---|---|
| 2+ years of weekly national spend on 3-10 channels | ✅ |
| Short history (< 1 year) or a single channel | ❌ Not enough variation to identify anything |
| Always-on with no meaningful spend changes | ❌ Nothing for the model to learn from |
| iOS-era with fragmented measurement | ⚠️ Use MMM as the top layer, conversion lift and geo holdouts as calibration |
| Pricing / product launches mid-window | ⚠️ Must be in the model as separate events, not ignored |

## Limitations

1. **Endogeneity.**  Spend is not exogenous: media teams spend more when
   conversions are expected to be high (holidays, launches).  MMM will pick up
   the seasonal correlation and attribute it to channels if seasonality isn't
   modelled carefully.  Include explicit holiday / launch flags.
2. **No lift calibration.**  The numbers above are the model's; whether they
   are *correct* depends on whether the DGP (or, in real life, the real world)
   satisfies the adstock + Hill form.  Always calibrate MMM outputs against a
   geo holdout or conversion-lift result (case 01 and 03) when you can.
3. **Aggregation.**  Weekly national MMM can't see DMA-level heterogeneity.
   For geo-granular budget calls, estimate MMM at DMA-level or use geo lift.
4. **Cookie loss / ATT regime change.**  MMM is least fragile to tracking loss
   because it models spend → outcome at the aggregate level.  But if the
   outcome measurement itself changes partway through (e.g., app installs post-
   iOS 14.5), break the series.

## References

- Jin, Y., Wang, Y., Sun, Y., Chan, D., Koehler, J. (2017). *Bayesian Methods
  for Media Mix Modeling with Carryover and Shape Effects.*
- Chan, D., Perry, M. (2017). *Challenges and Opportunities in Media Mix
  Modeling.* Google.
- Hanssens, D., Parsons, L., Schultz, R. (2001). *Market Response Models.*
- Wang, Y. et al. (2017). *Bias correction for paid search in media mix modeling.*
  Google.
