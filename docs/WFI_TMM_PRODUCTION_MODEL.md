---
title: Water-Ice Deposition on the Roman Wide Field Instrument During Commissioning from RCS Flat Fields and Stellar Photometry
author: 'Dylan\ Paterson$^{1}$ and Amber\ Malpas$^{1}$'
header-includes:
  - \usepackage{titling}
  - \pretitle{\begin{center}\fontsize{13pt}{16.5pt}\selectfont\bfseries}
  - \posttitle{\end{center}}
  - \preauthor{\begin{center}\large}
  - \postauthor{\end{center}}
  - \predate{}
  - \postdate{}
  - \date{}
  - \renewcommand{\[}{\begin{equation}}
  - \renewcommand{\]}{\end{equation}}
---

\vspace{-1.4em}
\begin{center}
{\small\textit{with}}\\[3pt]
{\small Jay~Anderson$^{2}$, Thomas~Barclay$^{3}$, Andrea~Bellini$^{2}$, David~P.~Bennett$^{4}$, Aparna~Bhattacharya$^{4}$, Luke~Bouma$^{5}$, Alison~Crisp$^{1}$, Alison~Duck$^{6}$, Ashley~Elliott$^{3}$, B.~Scott~Gaudi$^{1}$, Ryusei~Hamada$^{7}$, Casey~Lam$^{5}$, Jessica~R.~Lu$^{8}$, Peter~McGill$^{9}$, Matthew~Penny$^{10}$, Jennifer~Sobeck$^{5}$, Sean~K.~Terry$^{4}$, and Himanshu~Verma$^{10}$}
\end{center}

\begin{center}
\footnotesize
$^{1}$Department of Astronomy, The Ohio State University, 4055 McPherson Laboratory, 140 West 18th Avenue, Columbus, OH 43210, USA\\
$^{2}$Space Telescope Science Institute, Baltimore, MD 21218, USA\\
$^{3}$NASA Goddard Space Flight Center, Greenbelt, MD 20771, USA\\
$^{4}$Department of Astronomy, University of Maryland, College Park, MD 20742, USA\\
$^{5}$IPAC, California Institute of Technology, Pasadena, CA 91125, USA\\
$^{6}$Jet Propulsion Laboratory, California Institute of Technology, Pasadena, CA 91109, USA\\
$^{7}$Department of Earth and Space Science, Osaka University, Toyonaka, Osaka 560-0043, Japan\\
$^{8}$Department of Astronomy, University of California, Berkeley, CA 94720, USA\\
$^{9}$Lawrence Livermore National Laboratory, Livermore, CA 94550, USA\\
$^{10}$Department of Physics and Astronomy, Louisiana State University, Baton Rouge, LA 70803, USA
\end{center}

**Abstract.** Water ice deposited on the Nancy Grace Roman Space Telescope's
Wide Field Instrument (WFI) detectors alters their wavelength-dependent response
through thin-film interference. We combine high-cadence Relative Calibration
System (RCS) flat fields in six LED bands (624--1670 nm) with multi-epoch stellar
photometry in eight broad filters (470--2335 nm). A thin-film optical model
infers spatially resolved ice thickness from the flats, and joint fitting with
stellar photometry refines the histories and detector response between and
beyond the LED bands. Across 12 September--14 December 2026 (four intervals
separated by two brief decontaminations and an extended dryout, allowing residual
ice after each reset), mean deposition declined from 10.0 to 9.1 and
8.0 nm/day, reaching 314.0 nm in WFI10 (above the nominal 300 nm limit for
fixed $n_{\mathrm{ice}}=1.25$) before the dryout. Afterward, the mean rate fell
31% to 5.5 nm/day (4.9--6.3 nm/day across detectors), scaling down nearly
uniformly across the focal plane and consistent with substantial depletion of a
local volatile reservoir. Conditional on adopted photometric nuisance
corrections, the RCS-only optical model lowers stellar residual scatter in all
144 detector/filter combinations (median reductions up to 80.8% in F129 and
76.3% in F087), while joint fitting yields the largest further gains in F213
(14.0%) and F062 (13.3%). For the Galactic Bulge Time-Domain Survey (GBTDS),
completing 70.5-day seasons without mid-season decontaminations (~4.3 nm/day)
still requires a further ~30% drop on the fastest detectors, and blended
microlensing targets benefit from time-varying composite-SED ice modeling.
Slitless-prism spectroscopy can independently test the reconstruction.

## 1. Introduction

Water ice accumulating on the Nancy Grace Roman Space Telescope Wide Field Instrument
(WFI) detectors during commissioning alters their wavelength-dependent response
through thin-film interference. Left uncorrected, this evolving response introduces
time- and color-dependent photometric errors across the focal plane, and monitoring
ice thickness relative to the nominal 300 nm operational limit is essential for
scheduling spacecraft decontamination events. Tracking both ice thickness and
deposition rate therefore requires measurements with high temporal cadence and
broad spectral coverage.

The Relative Calibration System (RCS) repeatedly illuminates the 18 WFI detectors in
six narrow LED bands, providing a high-cadence flat-field record of the evolving
optical stack and its sensitivity to ice across four modeled intervals from
September through December 2026, separated by the second and third spacecraft
decontaminations and the first RCS observation after the extended fourth
decontamination dryout. The RCS
observations analyzed here come from Commissioning Activity Requests (CARs) 190
and 216. CAR201 stellar photometry measures field stars through eight broad WFI
filters, providing complementary wavelength information between and beyond the
LED bands. Together, these data constrain spatially resolved ice evolution and the
detectors' broader spectral response.

This paper describes the observations and reduction (Section 2), develops the
transfer-matrix method (TMM) optical stack and ice-deposition model (Section 3),
and presents two modeling stages: the RCS-only fit (Stage 1, Section 4) and the
joint fit incorporating CAR201 stellar photometry (Stage 2, Section 5). Section
6 compares their reconstructions and residuals. Section 7 interprets the
post-Decon4 deposition-rate reduction and discusses the implications of WFI ice
deposition for the Galactic Bulge Time-Domain Survey (GBTDS), including
microlensing light-curve modeling and mid-season decontamination scheduling.
Section 8 summarizes our conclusions, discusses limitations, and outlines an
independent validation test using slitless-prism spectroscopy from CAR192
(Program 1042).

## 2. Observational Data and Reduction

Elapsed days are measured from the reference epoch $t_0$ at
`2026-09-12T01:25:50.714 UTC`, immediately after the first spacecraft
decontamination event (Decon1). The first modeled segment therefore begins just
after Decon1 and ends at Decon2. Decon2 and Decon3 denote the second and third
spacecraft decontamination events; they reset the ice-history segments at
`2026-09-24T23:12:29.895 UTC` and `2026-10-20T20:34:44.531 UTC`, respectively
(elapsed days 12.90740 and 38.79785). An extended fourth decontamination dryout
(Decon4) began after `2026-11-18`, creating a 9.8-day gap in RCS monitoring. We begin a new ice-history segment at the first
RCS observation after the dryout, `2026-11-28T17:39:25.115 UTC` (elapsed day
77.67609); this observational boundary is distinct from the start of Decon4.
The RCS observation sequence extends through
`2026-12-14T05:19:02.725 UTC`.

The analysis combines three observational data sets: two RCS flat-field programs
(CAR190 and CAR216) and broad-band stellar photometry from CAR201 (Table 1).

| Data set | Program | Measurement | Calibrated products |
| --- | --- | --- | --- |
| CAR190 | 1039 | Six-LED RCS observations | MAST Level-2 WFI flats; all exposures retained. |
| CAR216 | 1063 | Higher-cadence six-LED RCS cycles beginning at Decon2 | MAST Level-2 WFI flats; complete six-LED cycles retained at nominal four-hour cadence where available. |
| CAR201 | 1043 | Stellar WFI imaging photometry | MAST Level-2 images for broad-band detector-response measurements. |

**Table 1. Observational data sets and calibrated products.**

Figure 1 compares the six LED spectra with the broad-filter effective areas,
showing their complementary wavelength coverage.

We use the calibrated Level-2 RCS flats and exposure metadata (observation times
and program identifiers) as archived at MAST, without recalibration. Calibration
metadata retrieved on 15 December 2026 identify the CAR190 products as RomanCal
1.2.0 with CRDS context `roman_0104.pmap`, while CAR216 products span RomanCal
1.0.2 and 1.0.3 with CRDS contexts `roman_0072.pmap`, `roman_0075.pmap`,
`roman_0076.pmap`, and `roman_0077.pmap`.
From the higher-cadence CAR216 sequence, we retain complete six-LED cycles at
nominal four-hour cadence where available, preserving gaps in the observing
sequence.

![Figure 1. RCS LED spectra, WFI02 effective areas, and an example field-star photon SED.](./figures/wfi02_spectral_coverage.png)

**Figure 1. Spectral coverage of the RCS and stellar observations.** (a) Six
RCS LED spectra, shown relative to each LED's peak and truncated below the
five-percent cutoff used in the RCS integral. (b) WFI02 effective-area curves
for the eight imaging filters, each normalized to its own peak. (c) Illustrative
photon spectrum for a K-type star observed on WFI02 (Gaia DR3 source
2128134408017300864; $T_{\mathrm{eff}}=4861\,\mathrm{K}$, $\log g=1.96$),
reconstructed from its posterior-median stellar parameters and normalized to its
peak. The vertical markers show the six LED centers. Independent peak
normalization in each panel emphasizes the relative wavelength coverage.

### 2.1 Shared RCS Pixel-Pair Reduction

Both programs use the six RCS light-emitting diodes (LED1--LED6), with spectral
peaks at 623.521, 852.803, 1038.585, 1269.758, 1481.241, and 1670.169 nm. The
measured spectra use band-specific scan windows. After applying the 5%-of-peak
cutoff used in the RCS integrals, the retained LED support spans
approximately 605--1744 nm (Figure 1); Stage 1 tabulates its full-wavelength
spectral cache over 480--2700 nm, while the analytic TMM optical stack itself
is evaluated directly on each detector's 5 nm stellar effective-area grid
(470--2335 nm) in Stage 2 (Section 3.1). The following pair selection, corrections,
and tile summaries apply to both programs.

For each detector and LED, measurements are referenced to that LED's first
exposure in time. A pixel pair is kept only if its data-quality (DQ) value is
zero in both images, both the reference and current unscaled counts are finite
and strictly positive, and the dark-subtracted photodiode signals used for
exposure scaling are positive. We apply no additional outlier clipping on flux
changes, so unflagged defects remain in the sample.

We divide each 4096-by-4096 detector image into a 16-by-16 grid of 256-by-256-pixel
tiles, each covering up to 65,536 native pixel pairs. For each tile, LED, and
exposure, we summarize retained pairwise log changes with the quantities below
(Eqs. 1--4) and fit an independent ice-thickness history.

For each retained pair, the uncorrected change is

$$
x_i^{\mathrm{raw}}(t) = \ln C_i(t) - \ln C_i(t_{\mathrm{ref}}).
$$

The RCS integrating sphere houses dual-redundant Side A and Side B hardware
paths, each with independent LED banks across the six wavelength bands and
internal monitoring photodiodes (Schlieder et al. 2024; Cromey et al. 2025).
Because the two sides use physically distinct LEDs, photodiodes, and
illumination coupling inside the sphere, switching between them (an RCS side
swap) introduces LED-dependent steps in both the detector counts and the
photodiode readings that are unrelated to ice growth and would otherwise bias
the inferred ice history.
Photodiode scaling removes changes in LED output, while separate image-count
and photodiode factors correct the RCS side swap. Both corrections are
multiplicative count factors (additive offsets in log response); for each
detector and LED, we fit continuous splines with a log-step at the side-swap
boundary. Each factor is one before the event. Let $f_{\mathrm{img}}(t)$ and
$f_{\mathrm{PD}}(t)$ denote these factors, and let $p(t)$ be the dark-subtracted
photodiode-2 signal. For each LED, $p_{\mathrm{ref}}$ is its first photodiode
measurement not marked as warm-up. The scale is $p_{\mathrm{ref}}/p(t)$. For
a reference/current pair, the combined log offset simplifies to

$$
c_{\mathrm{side}}(t)=
\ln\!\left[
\frac{f_{\mathrm{img}}(t)}{f_{\mathrm{PD}}(t)}
\frac{p(t_{\mathrm{ref}})}{p(t)}
\right],
\qquad
f_{\mathrm{img}}(t_{\mathrm{ref}})=f_{\mathrm{PD}}(t_{\mathrm{ref}})=1.
$$

The corrected pair value is $x_i^{\mathrm{side}}=x_i^{\mathrm{raw}}+c_{\mathrm{side}}$. The same first
non-warm-up photodiode reference is used across Programs 1039 (CAR190) and
1063 (CAR216).

The reduction also corrects count changes for detector temperature and for
step changes in the overall signal level associated with moves of the Alignment
Compensation Mechanism (ACM), a six-degree-of-freedom hexapod that positions
the 18-detector focal plane assembly for on-orbit focus and alignment control
(Schlieder et al. 2024; Cromey et al. 2025). Repositioning the focal plane
alters the RCS illumination geometry and optical coupling onto the detectors,
introducing discrete count-level steps that must be removed before modeling
the thin-film ice response.
The temperature predictor is the detector electronics strap temperature,
averaged over five-minute intervals (telemetry channel
`WFI_MCE_ADC_WTSM00`). A fixed quadratic in log-count space is used for each
tile:

$$
c_T(T) = c_1\,(T-T_{\mathrm{ref}}) + c_2\,(T-T_{\mathrm{ref}})^2.
$$

Here $T_{\mathrm{ref}}$ is the operating-temperature reference. The temperature
correction is zero at $T_{\mathrm{ref}}$ and is applied equally to all six LEDs for a
tile. ACM steps are constant log-count offsets beginning at identified event
times. Some offsets are shared across all LEDs; others are LED-specific.

Because the archived CAR190 (Program 1039) and CAR216 (Program 1063) flats use
different RomanCal and CRDS calibration versions (Section 2), we estimate a
residual program-dependent throughput offset separately for each tile after
photodiode and side-swap corrections and before fitting ACM steps. At each
suitably sampled transition between Programs 1039 and 1063, local linear trends
in the temperature-adjusted log counts from the three measurements immediately
before and after the transition are extrapolated to the transition time. We
exclude windows when the observations adjacent to the transition are more than
one day apart, any interval in the six-measurement window exceeds 1.5 days, the
temperature range exceeds 1 K, or an identified count-step event occurs.
Estimates supported by at least four LEDs are combined within each transition,
then across transitions in both directions using robust medians. We apply the
resulting single grey offset to all six Program 1063 series, relative to
Program 1039, only when at least three transitions support a common offset
consistent in sign across both transition directions and exceeding both 0.001 in
log counts and three times the robust scatter (1.4826 times the median absolute
deviation); otherwise the offset is set to zero.

For each tile, LED, and observation group, let $N$ be the valid-pair count and
define the raw sufficient statistics $S=\sum_{i=1}^{N}x_i^{\mathrm{raw}}$ and
$Q=\sum_{i=1}^{N}(x_i^{\mathrm{raw}})^2$. An accumulated per-LED
reference-relative log offset $c$ transforms these statistics directly:

$$
S' = S + Nc, \qquad Q' = Q + 2cS + Nc^2.
$$

The reduction applies count-space corrections before forming corrected group
statistics, using UTC event times shared across detectors and factors estimated
at detector, tile, or LED level as described above. Table 2 summarizes their
scope and timing.

#### Correction terms and timing

| Correction | Scope | Timing or event times (UTC) |
| --- | --- | --- |
| Photodiode scaling | Per LED; first non-warm-up PD2 reading is the reference | Applied exposure by exposure |
| RCS side swap | Separate image-count and photodiode factors per detector and LED | Fitted boundaries span 2026-10-06 08:07–08:18 across LEDs |
| Temperature-dependent sensitivity | Per-tile quadratic, applied equally to all six LEDs | Applied per exposure when five-minute `WFI_MCE_ADC_WTSM00` telemetry is available |
| ACM signal-level steps | Shared-grey or LED-specific log offsets | Shared-grey: 2026-09-14 23:52, 2026-09-23 08:49, and 2026-10-09 04:49; per LED: 2026-09-27 15:10 and 2026-10-04 04:54 |
| Program alignment | One grey offset per tile, shared across LEDs; Program 1039 is the reference | Estimated from clean transitions in both directions; applied to Program 1063 |

**Table 2. Scope and timing of count-space corrections applied before forming the RCS statistics.**

Figure 2 illustrates the net effect of these corrections for WFI02 tile 135.
In the uncorrected series, discrete instrumental steps are prominent within the
ice-growth segments, including the early shared-grey ACM offset in mid-September
and the large LED-dependent RCS side-swap jump on 6 October (exceeding 0.1 in
log response in LED 1). Applying photodiode scaling, side-swap factors,
temperature correction, and ACM offsets removes these discontinuities and
recovers smooth, repeatable interference curves within each decontamination
interval, with CAR190 and CAR216 aligning consistently across all six LEDs.

![Figure 2. Raw and corrected RCS responses for WFI02 tile 135, marked by program.](./figures/wfi02_tile135_raw_vs_corrected.png)

**Figure 2. Net effect of the RCS count-space correction sequence.** Each panel
shows one LED for WFI02 tile 135. Blue points are uncorrected reference-relative
log responses from unscaled detector counts; orange points are the same matched
exposures after photodiode/side-swap, temperature-gain, and ACM corrections.
Circles mark CAR190 (Program 1039); triangles mark CAR216 (Program 1063). The
separation of the colored series shows the net change introduced by the
preprocessing sequence. Dotted, dash-dot, and dash-dot-dotted vertical lines
mark the Decon2 reset, Decon3 reset, and post-Decon4 dryout segment start,
respectively.

### 2.2 CAR201 WFI Photometry and Source Matching

CAR201 WFI photometry is derived from MAST Level-2 calibrated images in Program
1043. Stellar fluxes are measured with forced apertures at known source
positions on all 18 detectors, including initial and post-roll positions. The
measurements cover filters F062, F087, F106, F129, F158, F184, F146, and F213.

The source list comes from Gaia Data Release 3 (DR3; Gaia Collaboration et al.
2023): a 0.75-degree-radius
circle centered at right ascension 294.3170 degrees and declination 46.3557
degrees, selected solely by Gaia $G$ magnitude ($13\le G<21.5$) without
temperature cuts. The query contains 85,297 sources; 52,173 are in the fainter
subset ($19\le G<21.5$).

Gaia, Pan-STARRS, and 2MASS photometry provide the catalog inputs for stellar
SED estimates used in the joint detector-response model; the matching and
acceptance rules are summarized here.

For the fainter stars, Pan-STARRS DR2 (Flewelling et al. 2020) mean
point-spread-function (PSF)
photometry is matched to Gaia positions within one arcsecond. Gaia positions are
propagated from epoch 2016 to an approximate Pan-STARRS epoch of 2012 using Gaia
proper motions where available; missing proper motions are flagged. A
Pan-STARRS measurement is rejected if multiple counterparts lie within one
arcsecond or the same counterpart is assigned to another Gaia source, including
a brighter source. We also apply an approximate brighter-neighbor veto to flag
likely blends.

Two Micron All Sky Survey (2MASS; Skrutskie et al. 2006) point-source matches use Gaia positions
propagated to each candidate observation date. A match must be within one
arcsecond, have no other 2MASS candidate within two arcseconds, and not be
shared with another Gaia source. 2MASS quality flags are used to exclude
individual band measurements.

Brighter stars ($13 \le G < 19$) use Gaia and 2MASS photometry, without
Pan-STARRS. Their 2MASS measurements are restricted to quality flags A--C and
uncertainties below 0.2 mag. Every star in this bright subset has at least
three usable Gaia-band measurements.

For the joint ice fit, we use the first eleven visits through 31 October 2026,
matched by source, filter, and visit. They comprise Execution Plan 3 (EP3)
passes 1--6 and Execution Plan 4 (EP4) passes 1--5. The roll separates EP4 pass
1 from pass 2 and moves many
stars to new detector positions. Because no large-scale flat (L-flat) was applied
to these CAR201 measurements, the changed positions can produce flux steps from
spatial response variation, apart from the time-dependent ice signal. The median
timestamp of the first post-roll pass is `2026-10-18T09:39:36.654 UTC`. We discard
exposures flagged `DO_NOT_USE` (bit 1) and remove any star entirely if any of its
measurements is flagged `SATURATED` (bit 2). Retained rows must have finite
magnitudes and positive finite photometric uncertainties.
Each source/filter group must have at least two visits, and each star must
have a successful spectral-energy distribution (SED)
estimate as described below.

Across the 18 detector-specific fit samples, the CAR201 data comprise 9,480
distinct Gaia sources and 605,084 valid detector/filter/visit measurements.
Each source is counted once in the source total, while every valid
detector/filter/visit contributes to the measurement total.

For photometric weighting, we tabulate each detector's Roman WFI v8
effective-area curve (see Data Availability) on a 5 nm grid over its full nonzero
support.

### 2.3 Stellar SED Estimation

Each star is fit with a grid of PHOENIX/BT-Settl stellar-atmosphere spectra
(Husser et al. 2013; Allard et al. 2012) to
estimate its wavelength-dependent spectral energy distribution (SED). Dust
attenuation follows the Fitzpatrick (1999) extinction law, with the
total-to-selective extinction ratio $R_V=3.1$ fixed; extinction $A_V$ is fit
for each star. Model fluxes are integrated through Gaia EDR3 passbands and zero
points (Gaia Collaboration et al. 2021), Pan-STARRS, and 2MASS response curves.

The fit varies five parameters: effective temperature (3000--10,000 K),
surface gravity ($\log g$, base-10 logarithm in cm/s$^2$, from 0 to 5.5),
metallicity (-1 to $+0.5$ dex relative to solar), visual extinction $A_V$
(0--4 mag), and overall flux normalization.
Every source with at least one usable measurement is fit; faint sources with one or
two bands are flagged as weakly constrained, with their SED estimates largely
determined by the priors.

For a faint-star SED fit, each photometric measurement must have a finite
magnitude and finite positive uncertainty. The catalog retains single-detection
Pan-STARRS measurements and imposes no upper cut on their ordinary photometric
uncertainties. A faint-star 2MASS band requires an accepted quality flag, a
finite positive uncertainty below 8 mag (larger values are catalogue flags),
and no contamination flag; poor-profile-fit `E` flags are retained and recorded,
while upper limits (`U`) and unusable (`F` or `X`) measurements are excluded.
These criteria filter individual bands while retaining the star in the SED
sample.

The SED fits use nested sampling (`dynesty`; Speagle 2020) with 80 live points
and stop when the estimated remaining log evidence is below 1
($\mathrm{dlogz}=1$). Each fitted
star has 128 approximate posterior draws; each draw is a complete extincted
spectrum that retains correlations across wavelength. We apply a 0.03 mag floor
to photometric uncertainties for calibration and model error, then treat flux
uncertainties as independent and Gaussian.

The SED posterior conditions on the Fitzpatrick extinction law and selected
atmosphere-model family, with uncertainty represented through the fitted
stellar parameters. Rather than marginalizing over the 128 posterior draws, the
joint forward model evaluates one photon spectrum per star from its
posterior-median parameters and the BT-Settl grid. The likelihood includes the
reported photometric uncertainties and fitted detector-level excess scatter.
Within the 52,173-star
faint subset ($19\le G<21.5$), 50,445 stars lack usable 2MASS detections, and
1,441 have only one or two usable photometric bands across Gaia, Pan-STARRS, and
2MASS combined. These sparse-band SED constraints depend strongly on the
adopted atmosphere and extinction models.

#### Independent Spectrum Checks

As a sanity check on our synthetic photometry, we compared the fitted BT-Settl
spectra for three stars and their Gaia/2MASS magnitudes against independent
intrinsic stellar spectra supplied by Tathagata Pal (private communication),
converting the supplied Gaia-band extinction $A_G$ to $A_V$ with the
Fitzpatrick law and integrating through the corresponding bandpasses; the
synthetic magnitudes broadly agreed, with minor band-to-band differences.

## 3. Physical Model of Ice Deposition

An ice film changes the optical phase accumulated by light traveling through
the detector's surface layers. Reflections from the layer boundaries then
interfere, making the detector response depend on both ice thickness and
wavelength. The TMM represents this layered optical system; the
ice-thickness-history model describes how the film thickness changes between
observations and resets.

### 3.1 TMM Optical Stack and Response

For each tile, the optical stack is

```text
air -> ice -> antireflection (AR) layer 1 -> AR layer 2 -> AR layer 3
     -> optically thick mercury-cadmium-telluride (HgCdTe)
```

The transfer-matrix method (TMM) calculates the amplitude and phase of
reflected light through the layers at the wavelengths sampled by each source
spectral energy distribution (SED). The unmodulated, ice-free reference
stack's complex amplitude reflection coefficient is denoted
$r_{\mathrm{TMM},k}(\lambda)$. The complex refractive index is $n+ik$. The
analytic TMM optical stack is evaluated directly at the wavelengths required by
each modeling stage—the retained LED bands (605--1744 nm) during Stage 1 fits,
a 480--2700 nm grid for the Stage 1 spectral response cache, each detector's
5 nm effective-area support (470--2330 or 470--2335 nm) in Stage 2 stellar
photometry, and a 1 nm export grid (475--2350 nm) for the packaged response
model—without extrapolating precomputed reflection curves across the 470--480 nm
blue edge. In all evaluations we assume:

- three independent AR layers;
- lossless AR layers, with $k=0$ fixed;
- light arrives perpendicular to the detector surface;
- 80 K reference optical constants for HgCdTe with composition $x=0.445$
  (Mouzali 2015), treated as optically thick (with the analytic absorption
  model for $k_{\mathrm{ref}}(\lambda)$ evaluated directly at all wavelengths
  and the tabulated $n_{\mathrm{ref}}(\lambda)$ clamped at its 1600 nm
  short-wavelength edge below 1600 nm, leaving smooth chromatic departures to
  the fitted spectral adjustments).

For incident admittance $Y_0$ and HgCdTe substrate admittance $Y_s$, let
$(U,V)$ be the transfer-boundary pair after the ice layer and the three AR
layers. The TMM substrate power is

$$
P_{\mathrm{sub}}=\operatorname{Re}\!\left(\frac{Y_s}{Y_0}\right)
\left|\frac{2Y_0}{Y_0U+V}\right|^2.
$$

For the ice-free reference stack, let
$P_{\mathrm{sub}}^{\mathrm{ice\text{-}free}}(\lambda)$ be the substrate power
with the ice layer removed. Adding ice of thickness $d$ changes the
transfer-boundary pair and produces
$P_{\mathrm{sub}}^{\mathrm{ice}}(\lambda,d)$. Their ratio describes the
wavelength-dependent response change caused by ice:

$$
\mathcal{R}_{k}^{\mathrm{RCS}}(\lambda,d)=
\frac{P_{\mathrm{sub},k}^{\mathrm{ice}}(\lambda,d)}
     {P_{\mathrm{sub},k}^{\mathrm{ice\text{-}free}}(\lambda)}.
$$

This monochromatic ratio connects the physical stack to the RCS measurement.
The measured LED energy spectrum weights the response across its finite band;
each relative spectrum is normalized to its peak, and samples below five
percent of that peak are excluded. For LED $\ell$, the band-integrated response is

$$
\begin{aligned}
\bar{\mathcal{R}}_{k,\ell}^{\mathrm{RCS}}(d)
&=\frac{\int S_{\ell}^{\mathrm{LED}}(\lambda)
P_{\mathrm{sub},k}^{\mathrm{ice}}(\lambda,d)\,d\lambda}
{\int S_{\ell}^{\mathrm{LED}}(\lambda)
P_{\mathrm{sub},k}^{\mathrm{ice\text{-}free}}(\lambda)\,d\lambda},\\
m^0_{k,\ell}(t)
&=\ln\bar{\mathcal{R}}_{k,\ell}^{\mathrm{RCS}}(d_{k,s(t)}(t))
-\ln\bar{\mathcal{R}}_{k,\ell}^{\mathrm{RCS}}(d_{k,0}(t_{\mathrm{ref},\ell})).
\end{aligned}
$$

Here $S_{\ell}^{\mathrm{LED}}$ is the measured LED energy spectrum,
$t_{\mathrm{ref},\ell}$ is that LED's first observation, and $s(t)$ denotes the
reset segment containing $t$. Thus $m^0_{k,\ell}$ is the TMM-predicted log
change before the fitted reset correction described below. Weighting Eq. (7) by
the measured LED energy spectra multiplied by $P_{\mathrm{sub}}^{\mathrm{ice}}$
is appropriate because the LED scans do not embed the detector's clean
quantum efficiency and each LED band is narrow enough that the $\lambda$ factor
converting energy to photon flux varies by only a few percent across the passband
and cancels nearly completely in relative flux changes (unlike the broad stellar
filters in Section 5.2).

The optical properties of the AR coating, HgCdTe substrate, and deposited ice
are parameterized separately.

#### Antireflection-Layer Parameters

Each tile has two fitted parameters per antireflection layer: thickness and
real refractive index. The bounds are:

- Thickness coordinate: $0.01\le\tau_j\le10$; physical thickness is
  $d_j=100\tau_j\,\text{ nm}$, for layers $j=1,2,3$.
- Refractive index: $1\le n_1\le4$; for layers $j=2,3$,
  $n_{j-1}\le n_j\le4$.
- Absorption index: $k_j=0$ for all three layers.

The coating prior is centered on a three-layer starting design at 1050 nm,
with optical thickness near one quarter of that wavelength and a geometric
sequence of indices based on nominal HgCdTe $n=3.6$. Thicknesses and indices
are mapped to bounded fit coordinates.

#### HgCdTe Parameters

Each tile has independent wavelength-independent logarithmic scale parameters
$\alpha_n,\alpha_k$ (whose exponentials yield positive multiplicative scales)
and smooth wavelength-dependent corrections
$\delta_n(\lambda),\delta_k(\lambda)$ to the reference HgCdTe optical
constants:

$$
\begin{aligned}
n(\lambda) &= n_{\mathrm{ref}}(\lambda)\,\exp\!\left(\alpha_n+\delta_n(\lambda)\right),\\
k(\lambda) &= k_{\mathrm{ref}}(\lambda)\,\exp\!\left(\alpha_k+\delta_k(\lambda)\right).
\end{aligned}
$$

#### Spectral Corrections to Optical Constants

The deterministic MAP fit allows broad log-space adjustments to AR $n$,
HgCdTe $n$, and HgCdTe $k$. The three AR layers have independent spectral
modulations:

$$
n_{\mathrm{AR},j}(\lambda)=n_{\mathrm{AR},j,0}
\exp[\delta_{n,\mathrm{AR},j}(\lambda)],\qquad j=1,2,3.
$$

Each AR-layer modulation (Eq. 9) and each HgCdTe modulation (Eq. 8) is a sum of
six broad Gaussian curves centered on the LED wavelengths listed in Section 2.1,
with width 500 nm. Subtracting the value at 1050 nm makes each adjustment zero
at the AR design wavelength.

#### Ice Optical Index and Incidence

We model the ice film as lossless ($k=0$) at normal incidence with a baseline
refractive index fixed at $n=1.25$, independent of wavelength and tile,
representative of cryogenic vapor-deposited amorphous water ice (Westley et al.
1998; Mastrapa et al. 2008). Because thin-film interference directly constrains
optical path length $n d$, physical thicknesses inferred under a fixed index
scale approximately inversely with the adopted $n$ (a $\pm 4\%$ shift in $n$
corresponds to roughly $\mp 12\,\mathrm{nm}$ at $300\,\mathrm{nm}$).

### 3.2 Tile Ice-Deposition Rate and Thickness-History Model

Each detector tile has an independent ice-thickness history. Ice deposits onto
the detector surface at a positive instantaneous ice-deposition rate. At each
observation-time node $t_i$, $q_i$ is the logarithm of that rate, measured in
nm/day. The ice-deposition rate at that node is positive by construction:

$$
\dot d_i=\exp(q_i).
$$

Stage 1 places one rate node at each distinct RCS repeat time, defined as the
mean time of the LED groups in that cycle. The representative WFI02 tile has
159 such nodes across the analyzed series. Each retained CAR216 cycle
contributes a node at the nominal four-hour cadence where available; the grid
otherwise follows the actual observation gaps and irregular CAR190 sampling.
The prior treats the log deposition rate at each node independently; the fit
imposes no temporal-smoothness penalty between neighboring nodes.

The log ice-deposition rate is interpolated linearly between time nodes. Within
reset segment $s$, integrating this rate gives the ice-thickness history in the
RCS-only fit:

$$
d_{k,s}(t)=d_{0,k,s}+\int_{t_s}^{t}\exp[\widetilde q_{k,s}(u)]\,du,
$$

where $t_s$ and $d_{0,k,s}$ are that segment's start time and fitted starting
ice thickness. The integral is evaluated interval by interval with 8-point
Gauss-Legendre quadrature.

Decon2, Decon3, and the first RCS observation after the Decon4 dryout
(Section 2) each initiate a new thickness-history segment with its own fitted
starting thickness. The model does not assume that any decontamination removes
all ice—particularly for the brief third decontamination; a nonzero post-event
thickness can represent residual ice remaining on the detector or ice deposited
soon after the event.

### 3.3 RCS Sufficient Statistics and Likelihood

The RCS-only fit uses per-tile sufficient statistics after the fixed
count-space corrections (Eq. 4); the reset boundaries in Section 2 define the
ice-history segments. For each tile, LED, and observation group, the reduction
retains:

- $N$: valid pixel-pair count;
- $S'$: corrected sum of pixel log changes;
- $Q'$: corrected sum of squared pixel log changes.

These sums are sufficient to reconstruct the exact Gaussian squared error for
any model prediction for that tile, LED, and observation group.

The observed group mean is $y=S'/N$. Let $m^0_{kg}$ denote the predicted
reference-relative log change from the band-integrated TMM response (Eq. 7).
For each tile $k$ and reset event $r\in\{1,\ldots,R\}$, we fit an incremental
wavelength-independent grey log-response correction $\gamma_{k,r}$; its
cumulative value in segment $s$ is
$\Gamma_{k,s}=\sum_{r=1}^{s}\gamma_{k,r}$ (with $\Gamma_{k,0}=0$ in the
reference segment), added to the observed group mean so that the predicted
unadjusted log-response change carries $-\Gamma_{k,s}$ (a multiplicative
throughput factor $\exp(-\Gamma_{k,s})$). We also fit a time-independent
log-response offset $\delta_{k,\ell(g)}$ for each tile $k$ and LED $\ell(g)$;
it is applied only to nonreference observations, leaving each LED's first
observation as its normalization anchor. The within-group residual sum of
squares is

$$
\mathrm{SSE}=Q'-\frac{(S')^2}{N}
  +N\left(m^0_{kg}
  +\mathbb{1}_{g\ne g_0(\ell(g))}\delta_{k,\ell(g)}
  -y_{kg}-\Gamma_{k,s(g)}\right)^2.
$$

The exact SSE (Eq. 12) separates into the data-only within-group scatter
$Q'-(S')^2/N$ and the model-dependent residual term above. The first group for
each LED is the reference, and the forward model compares each current response
with that LED's first observation.

The parameter-dependent part of the RCS negative log-likelihood (Gaussian
loss), omitting terms constant across model predictions, is

$$
\mathcal{L}_{\mathrm{RCS}}=
\frac{1}{2\sigma_{\log}^2}\sum_{k,g}
w_{kg}\,N_{kg}
\left[m^0_{kg}(\theta)
+\mathbb{1}_{g\ne g_0(\ell(g))}\delta_{k,\ell(g)}
-y_{kg}-\Gamma_{k,s(g)}\right]^2.
$$

Here $k$ indexes tiles, $g$ indexes LED/observation groups,
$y_{kg}=S'_{kg}/N_{kg}$
is the corrected observed mean, $m^0_{kg}$ is the TMM-predicted log change from
that LED's first observation, $\delta_{k,\ell(g)}$ is the fitted per-tile,
per-LED offset, $s(g)$ is the reset segment containing group $g$, and
$\Gamma_{k,s(g)}=\sum_{r=1}^{s(g)}\gamma_{k,r}$ is the cumulative post-reset
grey offset. Equivalently, the predicted observed log response is
$y^{\mathrm{pred}}_{kg}=m^0_{kg}+\mathbb{1}_{g\ne g_0(\ell(g))}\delta_{k,\ell(g)}-\Gamma_{k,s(g)}$.
$g_0(\ell)$ denotes the first observation group for LED $\ell$, so the indicator
is zero for the reference observation and one otherwise. Each offset has an
independent zero-centered normal prior with standard deviation 0.01 in log
response. The log-response noise scale is $\sigma_{\log}=0.005$. These are
fitted model nuisance parameters, not additional count-space corrections. The
weights $w_{kg}$ set the relative influence of each group. For each tile $k$,
let
$\widetilde N_k=\operatorname{median}_g(N_{kg})$ be its median valid-pixel
count. The per-tile normalization $w_{kg}=1/\widetilde N_k$ weights each group
by its valid-pixel count relative to the tile median.

The RCS-only fit's MAP objective combines the RCS loss (Eq. 13) with Gaussian
prior penalties:

$$
\mathcal{J}_{\mathrm{RCS-only}}(\theta)=
\mathcal{L}_{\mathrm{RCS}}+
\frac{1}{2}\sum_j\left(\frac{\eta_j-\mu_j}{s_j}\right)^2.
$$

Here $\eta_j$ is a fitted parameter in its prior coordinate, with prior center
$\mu_j$ and standard deviation $s_j$.

## 4. RCS-only TMM Model

Using the six LED time series, the RCS-only fit estimates the full optical stack
and independent per-tile ice histories, including AR and HgCdTe properties,
spectral adjustments, and deposition trajectories. The lossless ice refractive
index is fixed at $n=1.25$.

The full-stack transfer matrix (Eqs. 5--7) is evaluated while the optical state is being
fit. Once an optical state is fixed, trajectory evaluation interpolates
precomputed per-LED TMM response curves over ice thickness rather than
re-evaluating the transfer matrix at every time node.

### 4.1 RCS-only Fit Priors and Bounds

Table 3 summarizes the parameterizations, fixed conventions, and prior centers
and widths entering the Stage 1 MAP objective (Eq. 14). Broad priors regularize
weakly constrained optical and trajectory parameters, whereas the post-Decon3
starting thickness is anchored to each tile's independent constant-rate warm-up
fit to stabilize the brief third decontamination boundary.

| Quantity | Parameterization, prior, or fixed convention |
| --- | --- |
| AR thickness and real $n$ | Fit per tile within the physical bounds above; broad Gaussian around the 1050 nm quarter-wave design, standard deviation 10 in bounded coordinates |
| AR absorption $k$ | Fixed at zero |
| HgCdTe $n$ and $k$ scales | Independent logarithmic scale parameters $\alpha_n,\alpha_k$ per tile (yielding positive multiplicative scales); zero-centered normal priors, standard deviation 0.25 |
| AR $n$ (independent for each layer) and HgCdTe $n,k$ spectral adjustments | Six broad Gaussian wavelength modes anchored at 1050 nm; separate mode coefficients per AR layer; zero-centered normal priors in log scale, standard deviation 0.10 |
| Ice refractive index and incidence | Fixed at $n=1.25$ (wavelength-independent); lossless ($k=0$) at normal incidence |
| Initial, post-Decon2, and post-dryout starting ice thickness | Positive per tile; lognormal prior median 10 nm and log standard deviation 1.5 |
| Post-Decon3 starting ice thickness in the Stage 1 MAP fit | Positive per tile; lognormal prior median set from that tile's independent constant-rate warm-up fit; log standard deviation 0.10 |
| Ice deposition rate | Independent per-tile log-rate at every RCS repeat node, corresponding to a positive deposition rate; independent lognormal priors with median 12 nm/day and log standard deviation 1.5; no temporal smoothness penalty |
| Post-reset response offset $\gamma_{k,r}$ | One incremental wavelength-independent log correction per tile and reset (accumulated as $\Gamma_{k,s}=\sum_{r=1}^{s}\gamma_{k,r}$); zero-centered normal prior, standard deviation 0.1 |
| Per-LED log offset $\delta_{k,\ell}$ | One time-independent, wavelength-independent log-response offset per tile and LED, applied to nonreference observations; zero-centered normal prior, standard deviation 0.01 |

**Table 3. RCS-only fit parameterization, priors, and fixed conventions.**

### 4.2 emcee Search and MAP Optimization

The `emcee` ensemble search (Foreman-Mackey et al. 2013) begins with a
constant-in-time ice-deposition rate,
reducing the trajectory dimension while it explores the posterior over the
optical stack, ice thicknesses, and deposition rate. The highest-posterior
samples identify promising regions of parameter space. The best scalar rate is copied to every
time node to initialize the non-parametric trajectory. The deterministic MAP
fit then optimizes the full optical state and independent per-tile ice histories
together against the RCS likelihood, with priors regularizing weakly constrained
parameters.

The RCS-only fit's MAP estimate uses bounded trust-region reflective nonlinear least
squares. Parameters are scaled by their prior widths so optical, thickness, and
deposition-rate coordinates enter the optimization on comparable scales.
Convergence is assessed from objective-change and parameter-step criteria.

## 5. Joint RCS + Stellar Photometry Model

### 5.1 Motivation

The RCS measurements provide high-cadence constraints on ice evolution, but
their spectral coverage is limited to six LED bands. Stellar photometry from
CAR201 provides complementary measurements across eight broad filters, allowing
the wavelength-dependent detector response to be constrained between and beyond
the LED bands. The joint model starts from the optical state and ice histories
fitted by the RCS-only model. It adds a smooth spectral modulation of the ice-free
complex reflection and refines the ice histories jointly against both data sets.
The modulation is propagated through the ice layer when predicting measured
counts.

### 5.2 Joint Forward Model

For detector $D$, tile $k$, and wavelength $\lambda$, the modulated ice-free
air-side reflection is

$$
\begin{aligned}
r_{\mathrm{mod},D,k}(\lambda)
  &=r_{\mathrm{TMM},D,k}(\lambda)
    \exp\!\left[g_D(\lambda)+i\phi_D(\lambda)\right],\\
g_D(\lambda)&=\sum_{j=1}^{15}a_{D,j}B_j(\lambda),\\
\phi_D(\lambda)&=\sum_{j=1}^{15}p_{D,j}B_j(\lambda).
\end{aligned}
$$

The basis functions $B_j$ are shared across all tiles on a detector, while each
tile's baseline reflection $r_{\mathrm{TMM},D,k}(\lambda)$ remains fixed at its
Stage 1 value. This multiplicative modulation is an effective phenomenological
correction to the optical boundary between the detector stack and the ice film,
designed to absorb broadband and out-of-LED-band discrepancies with stellar
photometry; its individual coefficients need not correspond to a physically
realizable dielectric coating.

To guarantee passivity and unit zero-thickness normalization in the stellar
forward model (and in the exported response model), we map
$r_{\mathrm{mod},D,k}(\lambda)$ via the normal-incidence admittance transform
to the complex internal reflection coefficient viewed from the lossless ice
layer ($n_{\mathrm{ice}}=1.25$):

$$
\begin{aligned}
r_{\mathrm{int},D,k}(\lambda)
  &=\frac{(n_{\mathrm{ice}}-1)+(n_{\mathrm{ice}}+1)\,r_{\mathrm{mod},D,k}(\lambda)}
         {(n_{\mathrm{ice}}+1)+(n_{\mathrm{ice}}-1)\,r_{\mathrm{mod},D,k}(\lambda)},
\qquad
b=\frac{1-n_{\mathrm{ice}}}{1+n_{\mathrm{ice}}},\\
P_{\mathrm{sub},D,k}^{\mathrm{ice,mod}}(\lambda,d)
  &=\frac{(1-b^2)\left(1-|r_{\mathrm{int},D,k}(\lambda)|^2\right)}
         {\left|1+b\,r_{\mathrm{int},D,k}(\lambda)\,
          e^{4\pi i n_{\mathrm{ice}}d/\lambda}\right|^2}.
\end{aligned}
$$

During optimization, the forward model strictly enforces the passivity condition
$|r_{\mathrm{int},D,k}(\lambda)|^2<1$ at every wavelength. Because
$|b|=1/9<1$ and
$(1-|b||r|)^2-(1-b^2)(1-|r|^2)=(|b|-|r|)^2\ge 0$, passivity guarantees
$0<P_{\mathrm{sub},D,k}^{\mathrm{ice,mod}}(\lambda,d)\le 1$ identically for all
wavelengths and thicknesses (verified directly across all 4,608 fitted tiles in
Section 6). Defining the modulated ice-free transmission as
$P_{\mathrm{sub},D,k}^{\mathrm{ice\text{-}free,mod}}(\lambda)=
P_{\mathrm{sub},D,k}^{\mathrm{ice,mod}}(\lambda,0)$, the monochromatic
relative ice response is

$$
\mathcal{R}_{D,k}(\lambda,d)=
\frac{P^{\mathrm{ice,mod}}_{\mathrm{sub},D,k}(\lambda,d)}
     {P^{\mathrm{ice\text{-}free,mod}}_{\mathrm{sub},D,k}(\lambda)}
=\frac{\left|1+b\,r_{\mathrm{int},D,k}(\lambda)\right|^2}
      {\left|1+b\,r_{\mathrm{int},D,k}(\lambda)\,
       e^{4\pi i n_{\mathrm{ice}}d/\lambda}\right|^2},
$$

which satisfies $\mathcal{R}_{D,k}(\lambda,0)\equiv 1$ identically. In the
Stage 2 RCS data term, continuity with Stage 1 is preserved by propagating the
modulated admittance $Y_{\mathrm{mod}}=Y_0(1-r_{\mathrm{mod}})/(1+r_{\mathrm{mod}})$
through the ice-layer transfer matrix with each tile's Stage 1 boundary
normalization $U_{0,k}(\lambda)$ and substrate admittance $Y_s$; for a lossless
ice film, the resulting monochromatic ratio between thickness $d$ and $d=0$ is
algebraically identical to Eq. (17).

For CAR201 stellar photometry, Roman's detector-specific v8 effective-area
curves $A_{Df}(\lambda)$ already incorporate the clean detector quantum
efficiency. To avoid double-counting the clean substrate transmission, we
integrate the monochromatic relative ice response $\mathcal{R}_{D,k}$ directly
over the star's photon SED $S_s^{\mathrm{ph}}(\lambda)$ and the filter effective
area:

$$
\begin{aligned}
I_{sfv}
  &=\frac{\int S_s^{\mathrm{ph}}(\lambda)\,A_{Df}(\lambda)\,
          \mathcal{R}_{D,k(s,f,v)}\!\left(\lambda,d_{k(s,f,v)}(t_v)\right)\,d\lambda}
         {\int S_s^{\mathrm{ph}}(\lambda)\,A_{Df}(\lambda)\,d\lambda}\,
    \exp\!\left(-\Gamma_{D,k(s,f,v),s(v)}\right),\\
\widehat{\Delta m}_{sfv}
  &=-\frac{2.5}{\ln 10}\ln\!\left(\frac{I_{sfv}}{I_{sfv_0}}\right).
\end{aligned}
$$

Here $k(s,f,v)$ is the tile sampled by star $s$ in filter $f$ and visit $v$,
$s(v)$ is its reset segment, and
$\Gamma_{D,k,s}=\sum_{r=1}^{s}\gamma_{D,k,r}$ is the cumulative per-tile,
per-reset-segment log-response offset carried over unchanged from Stage 1
(Eqs. 12--13); the negative sign in $\exp(-\Gamma_{D,k,s})$ matches Stage 1's
convention in which $+\Gamma_{D,k,s}$ is added to the observed log flux. Unlike
the narrow LED bands in Eq. (7), the broad stellar imaging filters span
wavelength ranges over which the photon-counting factor $\lambda/(hc)$ varies
substantially across a bandpass, so Eq. (18) weights by each star's photon
spectrum $S_s^{\mathrm{ph}}(\lambda)\propto\lambda F_\lambda$ rather than an
energy spectrum. For the Stage 2 RCS term, the six LED bandpasses use the
wavelength nodes and quadrature weights of the reference bandpass
characterization. Both data terms share the modulated optical state and jointly
refined tile ice histories, with $\Gamma_{D,k,s}$ held fixed at its Stage 1
estimate. The reference visit $v_0$ is EP3 pass 1 for every star/filter group.

#### Spectral-Modulation Basis Specification

The 15 dimensionless basis functions $B_j(\lambda)$ in Eq. (15) span each
detector's nonzero effective-area support $[\lambda_{\min,D},\lambda_{\max,D}]$
using eight ordered wavelength knots: the blue and red support edges and the six
LED centers between them. They comprise seven smooth $\sin^2$ inter-knot gap
modes ($B_1,\ldots,B_7$, vanishing at every knot and peaking at each interval
midpoint), two raised-cosine endpoint modes ($B_8,B_9$, taking value unity at
the blue or red support edge and tapering to zero at the nearest LED), and six
raised-cosine nodal modes centered on LED1--LED6 ($B_{10},\ldots,B_{15}$,
taking value unity at their own LED and vanishing at adjacent knots). This
partition separates adjustments at the LED anchors from smooth variations across
the inter-LED gaps and beyond the blue and red LED limits. All 15 modes join
continuously with zero slope at every knot; their explicit piecewise definitions
are given in Appendix B (Eqs. 29--32).

Log-amplitude coefficients are bounded by $\pm 0.30$ for gap and LED modes and
$\pm 0.60$ at the endpoints; phase coefficients are bounded by $\pm 1$ rad.
Log-amplitude is regularized by relative-entropy and curvature penalties, and
phase coefficients receive a zero-centered quadratic penalty (Section 5.4,
Eqs. 26--28).

#### RCS and Stellar Photometry Data Terms

For CAR190 (Program 1039) and CAR216 (Program 1063), the model predicts an
energy-weighted response for each tile, LED, and observation. Predicted changes
are compared with the corrected sufficient statistics in Section 3.3 (Eq. 13),
with valid-pixel counts setting the Gaussian weights. Both the cumulative
post-reset grey offsets $\Gamma_{D,k,s}$ and the per-tile, per-LED offsets
$\delta_{k,\ell}$ from Stage 1 are held fixed at their Stage 1 MAP estimates
during Stage 2 optimization rather than being refitted.

To prevent roll-induced spatial-response steps from being misattributed to ice
evolution, a per-filter post-roll log-response offset $\zeta_f$ captures the
aggregate flux shift as stars sample new detector positions. The reference group
has $\zeta_{f,0}=0$; offsets apply to EP4 passes 2--5, after the EP3 passes and
EP4 pass 1 reference group. Each is fitted within bounds $\pm 0.25$.
This filter-wide offset absorbs only the mean roll step; it cannot correct
star-to-star spatial-response differences as sources move across the detector's
L-flat.

Photometric residuals use a Student-$t$ likelihood with four degrees of freedom
(Eq. 23). The reported measurement uncertainty and one detector-level excess
scatter term are combined in quadrature (Eq. 22). The heavy-tailed
likelihood downweights large residuals while retaining the reported uncertainty
for well-fitting observations.

#### Ice-History Refinement

Each tile starts from its RCS-only ice-thickness history, interpolated to the
union of RCS and CAR201 observation times within each reset segment. The joint
fit scales the starting thickness by $\exp(\delta d_{0,k,s})$ and multiplies
each nonnegative baseline thickness increment by $\exp(\delta q_{k,s,j})$.
The log-rate controls are interpolated at interval midpoints on an approximately
two-day grid. For a segment spanning $T$ days, $J_s=\max(2,\lceil T/2\rceil+1)$
controls are placed evenly between its first and last baseline times. These
exponential adjustments preserve positive thickness and deposition rates; reset
times and the fixed RCS-only post-reset response offsets are retained. The
adjustments are centered on the starting RCS-only history, with priors and bounds
given in Table 4.
Because the brief Decon3 leaves a weakly constrained, nonzero starting thickness
that trades off against early post-reset growth, Stage 2 keeps that boundary
close to the RCS-only estimate (log-prior width 0.10) while allowing the
subsequent rate controls to adjust (log-prior width 1.5).

### 5.3 Joint-Fit Priors and Bounds

| Quantity | Parameterization | Prior, bounds, or fixed convention |
| --- | --- | --- |
| Log-amplitude coefficients $a_{D,j}$ | Shared by tiles on a detector; gap/LED and endpoint coefficients | Bounds $\pm 0.30$ and $\pm 0.60$, respectively; relative-entropy and curvature penalties (Eqs. 26--27) |
| Phase coefficients $p_{D,j}$ | Shared by tiles on a detector | Bounds $\pm 1$ rad; zero-centered quadratic penalty (Eq. 28) |
| Segment-start thickness adjustments $\delta d_{0,k,s}$ | Log adjustments about the starting RCS-derived ice-thickness history, per tile and segment | Zero-centered normal prior; standard deviation 1.5, except 0.10 after the third decontamination; optimizer bounds $\pm\ln(4)$ |
| Rate multipliers $\delta q_{k,s,j}$ | Per-tile log multipliers on baseline deposition, with at-most-two-day knot spacing | Zero-centered normal prior, standard deviation 1.5; optimizer bounds $\pm\ln(4)$ |
| Post-reset response offsets $\Gamma_{D,k,s}$ | Fixed from the starting RCS-derived ice-thickness history; one cumulative offset per tile and segment | Retained at their Stage 1 MAP values |
| Per-LED log offsets $\delta_{k,\ell}$ | Fixed from Stage 1; one time-independent nonreference offset per tile and LED | Retained at their Stage 1 MAP values |
| Post-roll offset $\zeta_f$ | One log-response offset per filter to absorb the aggregate position-dependent response step; zero in the pre-roll group | Fitted within bounds $\pm 0.25$ |
| Star/filter baseline magnitude $b_{sf}$ | Constant star/filter brightness term in the median-centered data | Profiled under the Student-$t$ likelihood |
| Detector-level excess photometric scatter $\sigma_{\mathrm{det},D}$ | One positive scatter term per detector, added in quadrature to reported photometric uncertainty | Fitted within bounds $10^{-4}$--$100$ mmag |

**Table 4. Joint-fit parameterization, priors, and fixed conventions.**

### 5.4 Joint Objective

The joint objective combines the RCS and stellar-photometry likelihoods with its
regularization penalties:

$$
\mathcal{J}_{\mathrm{joint}}=
\mathcal{L}_{\mathrm{RCS}}+
\mathcal{L}_{\mathrm{phot}}+
\mathcal{P}_{\mathrm{ice}}+
\mathcal{P}_{\mathrm{entropy}}+
\mathcal{P}_{\mathrm{curvature}}+
\mathcal{P}_{\mathrm{phase}}.
$$

The joint fit uses the same group-mean Gaussian RCS loss defined in Section 3.3
(Eq. 13), with weight $w_{kg}=1/\widetilde N_k$ and
$\widetilde N_k=\operatorname{median}_g(N_{kg})$ for each tile. Thus each
group's residual is weighted by its valid-pixel count relative to that tile's
median.

For measurement $i=(s,f,v)$, let $y_i$ be the observed magnitude change in
millimagnitudes after subtracting the median for its star/filter group. The
modeled change, including the fitted post-roll offset, is

$$
\widehat m_{sfv}=-1000\frac{2.5}{\ln 10}
\left[\ln\!\left(\frac{I_{sfv}}{I_{sfv_0}}\right)+\zeta_{f,r(v)}\right],
\qquad \zeta_{f,0}=0,
$$

where $r(v)$ is the reference/post-roll group. The residual also includes a
constant star/filter baseline magnitude $b_{sf}$:

$$
e_i=y_i-\widehat m_{sfv}-b_{sf}.
$$

The baseline magnitude $b_{sf}$ is profiled separately for each star/filter
group under the Student-$t$ likelihood. It absorbs the relative offset between
the median-centered observations and the $v_0$-referenced model.

The effective Student-$t$ width is

$$
\sigma_{i,\mathrm{eff}}=
\sqrt{\sigma_{i,\mathrm{phot}}^2+\sigma_{\mathrm{det},D}^2},
$$

where $\sigma_{i,\mathrm{phot}}$ is the reported photometric measurement
uncertainty and $\sigma_{\mathrm{det},D}$ is the fitted detector-level excess
photometric scatter. With fixed degrees of freedom $\nu=4$, the parameter-dependent
Student-$t$ negative log-likelihood (NLL) is

$$
\mathcal{L}_{\mathrm{phot}}=
\sum_{i\in\mathrm{valid}}
\left[
\ln\sigma_{i,\mathrm{eff}}+\frac{\nu+1}{2}
\ln\!\left(1+\frac{e_i^2}{\nu\sigma_{i,\mathrm{eff}}^2}\right)
\right].
$$

The detector-level excess photometric scatter uses the bounds in Table 4.

Let $\delta d_{0,k,s}$ be the log adjustment to the starting ice thickness for
tile $k$ and reset segment $s$, and let $\delta q_{k,s,j}$ be the log
ice-deposition-rate multiplier at its two-day control point $j$. With prior
widths $\tau_s$ and $\sigma_{\delta q}$ from Table 4, their prior penalty is

$$
\mathcal{P}_{\mathrm{ice}}=
\frac{1}{2}\sum_{k,s}\left(\frac{\delta d_{0,k,s}}{\tau_s}\right)^2+
\frac{1}{2}\sum_{k,s,j}\left(\frac{\delta q_{k,s,j}}{\sigma_{\delta q}}\right)^2.
$$

The amplitude regularization favors a unit multiplier and integrates over
normalized inverse wavelength $u$. For detector $D$, this coordinate and its
inverse are

$$
u_D(\lambda)=
\frac{\lambda^{-1}-\lambda_{\max,D}^{-1}}
     {\lambda_{\min,D}^{-1}-\lambda_{\max,D}^{-1}},
\qquad
\lambda_D(u)=
\left[\lambda_{\max,D}^{-1}
+u\left(\lambda_{\min,D}^{-1}-\lambda_{\max,D}^{-1}\right)\right]^{-1}.
$$

Thus $u=0$ is the red support edge and $u=1$ is the blue edge (Eq. 25). In the
two regularization integrals below (Eqs. 26--27), $g_D(u)$ and $\phi_D(u)$ are
the wavelength-domain curves evaluated at $\lambda_D(u)$; the basis knots
and functions are unchanged.

$$
\mathcal{P}_{\mathrm{entropy}}=
\lambda_{\mathrm{entropy}}\int_0^1
\left[e^{g_D(u)}g_D(u)-\left(e^{g_D(u)}-1\right)\right]du.
$$

The curvature penalty limits rapid variation in log-amplitude $g_D(u)$ and
phase $\phi_D(u)$ as functions of inverse wavelength:

$$
\mathcal{P}_{\mathrm{curvature}}=
\frac{\lambda_{\mathrm{curvature}}}{2}\int_0^1
\left[
\left(\frac{g_D''(u)}{0.30}\right)^2+
\left(\frac{\phi_D''(u)}{1\,\mathrm{rad}}\right)^2
\right]du.
$$

The entropy integral is evaluated by trapezoidal quadrature; curvature is
estimated by second finite differences on the same uniform 513-point $u$ grid.
For a fit to detector $D$, the phase coefficients are regularized as

$$
\mathcal{P}_{\mathrm{phase}}=
\lambda_{\mathrm{phase}}\sum_{j=1}^{15}p_{D,j}^2.
$$

The production weights are $\lambda_{\mathrm{entropy}}=1890.6$,
$\lambda_{\mathrm{curvature}}=0.01$, and $\lambda_{\mathrm{phase}}=200$
(corresponding to a zero-centered Gaussian prior width of $0.05\,\mathrm{rad}$,
or $\approx 2.9^\circ$, on each phase coefficient). A
curvature-weight sweep on WFI01 across $10^{-4}$--$10^{-2}$ shifted CAR201
predictions by less than 1.4 mmag at the 95th percentile while leaving CAR190
weighted $\chi^2$ virtually unchanged; we adopt $0.01$ across all detectors.
For calibration, the WFI01 warm-start modulation is assigned an entropy penalty
of $2.91585$. Its unweighted inverse-wavelength integral is
$1.5423\times10^{-3}$, giving $\lambda_{\mathrm{entropy}}=1890.6$. At zero
modulation, $g_D(u)=0$ and the entropy integral vanishes.

We minimize the joint objective (Eq. 19) directly as a scalar function using
bounded L-BFGS-B.

## 6. Results

We illustrate the model in detail with detector WFI02 and representative tile
135, then summarize performance across all 18 WFI detectors in Appendix A. On
WFI02, the joint fit improves agreement with RCS and reduces CAR201
residual scatter, most strongly in F213 and F062. Across the 18 detectors, WFI02's mean CAR201 log-likelihood gain per
measurement lies below the array median (ranking 14th of 18; its total CAR201
gain ranks 12th of 18), whereas its mean RCS log-likelihood gain per group is
the largest of all 18 detectors (1.72 times the median; Appendix A).

All comparisons below are in-sample with respect to at least one fit: RCS
measurements enter both fits, and CAR201 measurements enter the joint fit. The
no-ice-correction reference assumes zero modeled ice response while physical ice
remains on the detector.

### 6.1 RCS Ice-Thickness Histories and Fit Agreement

Figure 3 shows the fitted ice-thickness histories and deposition rates for
representative WFI02 tile 135.

![Figure 3. RCS-only and joint-fit ice-thickness histories and rates for representative WFI02 tile 135.](./figures/wfi02_representative_ice_history.png)

**Figure 3. Ice-thickness history and ice-deposition rate for representative
WFI02 tile 135.** The upper panel compares the constant-rate preliminary fit (dashed
purple), RCS-only fit (blue), and joint fit (orange). The lower panel shows the
corresponding ice-deposition rates; the joint-fit rate is the derivative of its
fitted ice-thickness history evaluated on a dense date grid.
Dotted, dash-dot, and dash-dot-dotted vertical lines mark Decon2, Decon3, and
the first post-Decon4 observation, respectively; model curves are drawn
separately across each segment, leaving the extended Decon4 dryout (9.8-day
RCS gap) as an unobserved gap. The displayed trajectories are MAP estimates.
Stage 1 rate estimates are placed at RCS repeat nodes and interpolated in log
rate; the fit includes no temporal-smoothness penalty.

On representative WFI02 tile 135, the rate curve peaks near 23 nm/day just
after Decon2 and 12 nm/day after Decon3, compared with roughly 8--10 nm/day
over much of Segments 1--3. Because these rates are numerical derivatives of
the piecewise MAP thickness history, the brief post-reset peaks after Decon2
and Decon3 cannot cleanly separate rapid redeposition of locally mobilized
volatiles from boundary sensitivity or residual detector cooling. In the post-Decon4 segment, no analogous early rate spike is observed: tile 135
begins near 6--7 nm/day and stays near 4.2--6.5 nm/day (mean slope 5.7 nm/day)
across the 15.5-day interval. Rather than ruling out a brief post-dryout
transient, however, this absence is consistent with the delayed start of
post-Decon4 RCS monitoring: the ~20 nm starting thickness at the first
post-dryout epoch corresponds to roughly three days of accumulation after
recooling, when the short post-reset surge seen after Decon2 and Decon3 would
normally have already subsided.

The first modeled segment spans 12.907 days between the reference epoch and
Decon2, of which 11.3 days are covered by RCS observations. Preliminary,
unconverged fits to this short interval gave imprecise high rates and raised
concern that the inferred thickness would quickly reach the 300 nm operational
limit. With the completed four-interval dataset, the final fit now disentangles
detector-optics changes from ice thickness well enough to estimate the
segment-average and post-reset rates in Table 5 (detector-level segment rates
are tabulated in Table A4).

| Summary | Interval / time | Rate | Detector spread |
| --- | --- | ---: | ---: |
| Segment average | Post-Decon1--Decon2 (11.3 days) | 10.0 | 9.1--10.9 |
|  | Decon2--Decon3 (24.7 days) | 9.1 | 8.2--9.9 |
|  | Decon3--Decon4 (29.0 days) | 8.0 | 7.0--9.1 |
|  | Post-Decon4--final RCS observation (15.5 days) | 5.5 | 4.9--6.3 |
| Post-reset median | Decon2, 0.5 days after reset | 15.2 | 10.4--16.6 |
|  | Decon2, 7 days after reset | 10.1 | 9.0--10.8 |
|  | Decon2, 20 days after reset | 8.0 | 7.2--8.6 |
|  | Decon3, 0.5 days after reset | 11.8 | 8.2--14.2 |
|  | Decon3, 7 days after reset | 8.6 | 7.5--9.3 |
|  | Decon3, 20 days after reset | 6.7 | 6.0--7.3 |
|  | Post-Decon4, 0.5 days after first observation | 5.3 | 5.1--5.7 |
|  | Post-Decon4, 7 days after first observation | 5.8 | 5.3--6.4 |
|  | Post-Decon4, 14 days after first observation | 6.1 | 5.5--6.5 |

**Table 5. Segment-average and post-reset ice-deposition rates from the final
joint model.** Each detector's segment-average rate is the mean of its 256
tile-wise thickness slopes over the segment (parenthetical durations give the
fitted span between first and last RCS nodes in each segment); each post-reset
rate is the median across that detector's tiles at the stated elapsed time.
Segment rows report the mean and min--max range across detectors; post-reset
rows report the median and 10th--90th percentile across detector medians. Rates
and spreads are in nm/day. Reset jumps are excluded, and post-reset rates are
interpolated within each reset segment.

At the last Segment 3 observation before the extended Decon4 dryout
(`2026-11-18 21:37 UTC`), the joint-model thickness reaches a focal-plane
median of 286.9 nm (10th--90th percentile 257.0--304.5 nm) and a maximum of
314.0 nm in WFI10 tile 159 (with WFI01 reaching 313.7 nm), placing
802 of 4,608 tiles (17.4%) across 10 upper and central detectors above the
nominal 300 nm operational limit for fixed $n_{\mathrm{ice}}=1.25$. Because
these MAP estimates have no calibrated thickness uncertainty (and scale
inversely with the assumed ice refractive index; Section 3.1), they place the
upper/central focal plane near or slightly above the operational limit rather
than establishing a precise tile-level threshold crossing. At the Decon3
boundary, the fitted starting thickness is 49.6 nm median across 4,608 tiles
(10th--90th percentile 45.0--55.8 nm; full range 25.2--63.9 nm). This inferred
post-Decon3 thickness is consistent with substantial residual ice remaining
after the brief third decontamination, although its absolute value remains
sensitive to the adopted warmup-centered boundary prior (Table 3) and the
degeneracy with early post-reset deposition. Following
the extended Decon4 dryout, the fitted starting thickness at the first
post-dryout RCS observation (`2026-11-28 17:39 UTC`) is 20.5 nm median
(10th--90th percentile 16.1--23.8 nm; 99th percentile 31.3 nm, excluding one
isolated high-residual edge tile, WFI08 tile 143), consistent with roughly
three days of post-dryout accumulation during the delay between dryout
completion/recooling and the resumption of RCS monitoring (together with any
small residual ice). By the final observation on `2026-12-14 05:19 UTC`,
fitted ice reaches a median of 107.0 nm (10th--90th percentile 91.9--116.9 nm;
up to 123.2 nm across well-fit tiles on WFI10), well below the 300 nm limit.

Table 6 compares the focal-plane ice histories inferred by the RCS-only and
joint models across all 4,608 tiles. Introducing the detector-shared spectral
modulation and CAR201 photometry leaves the physical ice histories remarkably
stable: the pre-Decon4 median thickness shifts by 1.3 nm (0.5%), the median
tile-level absolute shift at pre-Decon4 is 0.82 nm (90th percentile 1.58 nm),
and segment-average deposition rates agree to within 0.12 nm/day across all
four intervals. We discuss the physical interpretation of the post-Decon4 rate
reduction in Section 7.1.

| Quantity (4,608 tiles) | RCS-only | Joint |
| --- | ---: | ---: |
| Pre-Decon4 median thickness (nm) | 285.6 | 286.9 |
| Pre-Decon4 maximum thickness (nm) | 313.0 | 314.0 |
| Post-Decon3 median starting thickness (nm) | 51.4 | 49.6 |
| Post-Decon4 median starting thickness (nm) | 17.6 | 20.5 |
| Final Segment 4 median thickness (nm) | 106.2 | 107.0 |
| Segment 1 mean rate (nm/day) | 10.05 | 10.01 |
| Segment 2 mean rate (nm/day) | 9.10 | 9.09 |
| Segment 3 mean rate (nm/day) | 7.92 | 8.01 |
| Segment 4 mean rate (nm/day) | 5.62 | 5.50 |

**Table 6. Robustness of inferred focal-plane ice histories between Stage 1
(RCS-only) and Stage 2 (joint RCS + CAR201).** Thickness summaries are computed
across all 4,608 tiles; segment mean rates are the averages of the 18
detector-mean tile slopes.

Figure 4 compares the corrected RCS group means with the RCS-only and joint fits;
its lower panels show the corresponding residuals.

![Figure 4. Corrected RCS data and the RCS-only and joint fits for WFI02 tile 135.](./figures/wfi02_tile135_rcs_model_data.png)

**Figure 4. RCS data and fits for WFI02 tile 135.** Each LED panel shows
corrected group means as black points with error bars, together with the
constant-rate preliminary fit (purple dashed), RCS-only fit (blue dashed), and
joint fit (orange). The joint fit uses the spectral modulation and refitted ice
history. Model curves are evaluated at the retained observation times and split
at Decon2, Decon3, and the post-Decon4 segment start. The residual panels show
data-minus-model residuals in millilog for the RCS-only and joint fits;
unconnected points are slightly offset in time for visibility, with a
horizontal zero line. Residual axes show the central 99.5\% range, with
triangles marking off-scale points.

### 6.2 Focal-Plane Ice-Thickness Pattern

Figure 5 shows the fitted per-tile ice thickness from the joint RCS and
stellar-photometry model across the full WFI at the end of Segment 2 before
Decon3, at the end of Segment 3 before Decon4, and at the final Segment 4
observation on 14 December 2026.
The maps show a persistent, broad spatial gradient across all three epochs,
with thicker fitted ice on upper and central detectors such as WFI01 and WFI10,
and thinner ice toward the bottom and outer edge of the focal plane (e.g.,
WFI03, WFI06, and WFI12). Although the absolute thickness at the end of Segment
4 is much lower after the extended dryout (107.0 nm median versus 286.9 nm
pre-Decon4), the relative spatial hierarchy across detectors is preserved
(Spearman $\rho=0.92$ in detector-mean deposition rate between Segments 3 and
4; Table A4).

![Figure 5. Fitted ice thickness from the joint RCS and stellar-photometry model across the WFI focal plane.](./figures/wfi_full_focal_plane_ice_thickness_segment_ends.png)

**Figure 5. Joint-model ice thickness across the WFI focal plane.** Each panel
maps the fitted thickness from the joint RCS and stellar-photometry model in all
256 tiles on each of the 18 detectors, using a shared color scale. Panel (a)
shows the last fitted node in Segment 2 before Decon3 (2026-10-19 15:33:38 UTC);
panel (b) shows the last Segment 3 node before Decon4 (2026-11-18 21:37:37 UTC);
and panel (c) shows the final Segment 4 node (2026-12-14 05:19:03 UTC). The
maps use the detector science-frame tile orientation. The color scale is
clipped to the 1st--99th percentiles of mapped tile values; colorbar end caps
indicate clipped values. The red cross marks `WFI_CEN`, the focal-plane center.

### 6.3 RCS Likelihood Scale and Residual Correlation

Figure 4 illustrates the temporal residual structure summarized below. The fixed
scale $\sigma_{\log}=0.005$ (5.0 millilog units) is a conservative effective
width for the count-weighted likelihood (Eq. 13). In the corrected RCS statistics, the
median within-group pixel standard deviation is $6.59\times10^{-3}$ in log
response (10th--90th percentile: $5.72\times10^{-3}$--$7.74\times10^{-3}$),
with a median of 64,394 valid pixel pairs per group. Treating those pairs as
independent gives a group-mean standard error of $2.60\times10^{-5}$, far below
the observed post-fit residuals.

Fit-residual summaries exclude each LED's initial reference observation. NMAD is
$1.4826$ times the median absolute deviation about the residual median. Across
the 18 detectors, the median RCS-only group-mean RMSE is
$0.821\times10^{-3}$ and the median NMAD is $0.549\times10^{-3}$ (detector
ranges $0.698$--$2.245$ and $0.484$--$0.964$, respectively, in units of
$10^{-3}$ log response). For the joint fit, the corresponding medians are
$0.773\times10^{-3}$ and $0.520\times10^{-3}$, with detector ranges
$0.654$--$2.226$ and $0.452$--$0.970$. The weighted $\chi^2$ divided by the
number of non-reference tile/LED observations has a median of 0.0267 for the
RCS-only fit (detector range 0.0194--0.1348) and 0.0237 for the joint fit
(0.0170--0.1316). Successive non-reference residuals are strongly
autocorrelated: median detector-level lag-one correlations are 0.80 for the
RCS-only fit and 0.79 for the joint fit (ranges 0.70--0.87 and 0.65--0.86).

The observed residual amplitudes and their strong temporal autocorrelation
indicate that independent-pixel counting statistics alone substantially
underestimate the empirical scatter about the fitted model. The weighted
$\chi^2$/group values are relative goodness-of-fit diagnostics rather than
reduced $\chi^2$ estimates; $\sigma_{\log}=0.005$ remains a conservative
effective scale.
The adopted RCS likelihood scale also determines the relative weighting of the
RCS and stellar-photometry constraints in the joint optimization (Eq. 19); the
resulting MAP estimates are therefore conditional on this choice.
Two distinct detector-level residual exceptions appear in Appendix A (Table A2):
WFI08 has the largest detector-wide RMSE (2.23 millilog) despite a typical NMAD
(0.52 millilog), driven by a single isolated high-residual edge tile (tile 143,
RMS 33.5 millilog; median WFI08 tile RMS is 0.71 millilog), with a smaller
cluster of edge tiles similarly raising WFI13's RMSE (1.29 millilog, NMAD 0.55
millilog). By contrast, WFI18 shows broadly elevated residuals across all tiles
and LEDs (NMAD 0.97 millilog, median tile RMS 1.45 millilog), with fewer valid
pairs than the other detectors and unweighted RMS rising from 1.41 millilog
before day 60 to 2.32 millilog in late Segment 3 (days 60--77.7) before
returning to 1.42 millilog after Decon4.

### 6.4 CAR201 Data and Predictions

A central validation of the thin-film physical model is how well the RCS-only
fit—constrained solely by internal six-LED calibration illumination—predicts
time- and wavelength-dependent magnitude changes in astronomical sources
observed through the telescope optics in CAR201. Across all 605,084 valid
CAR201 measurements spanning 18 detectors and eight filters (Table A1), the
RCS-only model lowers residual NMAD relative to no ice correction in all 144
detector/filter combinations (Table 7). Because the CAR201 comparison applies
the adopted photometric nuisance corrections (the per-filter post-roll
adjustment and profiled star/filter baseline magnitudes), this constitutes an
external test of the RCS-derived optical predictions conditional on those
nuisance corrections. In this comparison, the no-ice-correction reference sets
both the ice response and the Stage 1 reset-grey offsets $\Gamma_{D,k,s}$ to
zero (retaining only the roll adjustment and profiled baselines), whereas the
RCS-only prediction carries forward both the wavelength-dependent thin-film
response and the fixed Stage 1 reset-grey offsets; moreover, because CAR201
covers 28 September through 31 October 2026 (Segment 2 and early Segment 3), it
provides no direct stellar validation of late Segment 3 or post-Decon4
histories. Across the focal plane, the RCS-only model alone removes
a median of 80.8% of the residual scatter in F129, 76.3% in F087, 61.0% in
F184, and 38.5%--47.9% across the remaining five filters. Introducing Stage 2
spectral modulation and joint ice refinement lowers NMAD further in 132 of 144
detector/filter combinations (evaluated from unrounded NMAD values), with the
largest additional gains in the reddest and bluest edge filters beyond the LED
anchors: F213 (14.0% median additional reduction) and F062 (13.3%), followed by
F087 (5.2%).

| Filter | No-ice NMAD (mmag) | RCS-only NMAD (mmag) | Joint NMAD (mmag) | RCS-only reduction over no-ice | Additional joint reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| F062 | 10.90 | 6.58 | 5.52 | 38.5% | 13.3% |
| F087 | 17.49 | 4.14 | 3.76 | 76.3% | 5.2% |
| F106 | 5.64 | 3.34 | 3.32 | 40.4% | 0.9% |
| F129 | 17.38 | 3.17 | 3.04 | 80.8% | 2.9% |
| F158 | 6.05 | 3.01 | 2.91 | 47.9% | 2.9% |
| F184 | 10.44 | 3.98 | 3.90 | 61.0% | 0.9% |
| F146 | 3.55 | 2.09 | 2.07 | 38.8% | 2.8% |
| F213 | 12.08 | 6.44 | 5.43 | 47.7% | 14.0% |

**Table 7. Array-wide CAR201 NMAD performance by filter across all 18 WFI
detectors (605,084 measurements).** Columns report the median across the 18
detectors of each filter's NMAD and of the detector-by-detector fractional
NMAD reductions from no-ice to RCS-only and from RCS-only to the joint fit
(computed from the full-precision values summarized in Table A1), conditional
on the adopted per-filter roll adjustment and profiled star/filter baselines.

Figure 6 shows CAR201 data for WFI02 in the joint fit's model-conditioned
zero-ice frame. Across the six filters overlapping the RCS LEDs (F087, F106,
F129, F158, F184, and broad F146), the RCS-only and joint predictions are
nearly identical and closely track the observed multi-epoch magnitude changes,
including the roughly 50--60 mmag excursions in F087 and F129 and the muted
response in broad F146. The clearest differences appear in the edge filters
extending beyond the LED anchors: in F062 the RCS-only model underpredicts the
brightening peak, and in F213 it overpredicts the dimming slope, whereas the
joint fit's spectral modulation brings both filters into close agreement with
the observations.

![Figure 6. CAR201 data and fitted ice-induced magnitude response relative to a zero-ice stack for WFI02.](./figures/wfi02_full_car201_model_data.png)

**Figure 6. CAR201 ice-induced magnitude response relative to zero ice for
WFI02.** The panels summarize 33,645 valid measurements from 604 stars in eight
filters. Black points show median observed changes in the joint model's zero-ice
frame; bars span the 16th--84th percentiles. The transformation subtracts
profiled star/filter baselines, reset-gray and post-roll terms, then adds the
joint model's EP3 pass-1 response relative to its ice-free stack. CAR201 has no
direct ice-free visit, so this display is model-conditioned. Blue dashed curves
show the RCS-only response; orange curves and shading show the joint response
and 16th--84th percentile range. Zero denotes no modeled ice response for each
model's own ice-free stack. Dotted, dash-dot, and dash-dot-dotted lines mark
Decon2, Decon3, and the post-Decon4 segment start; dashed lines mark post-roll.
Between visits, curves use a 0.25-day grid and nearest available tile
assignment, splitting at resets and omitting the unobserved extended Decon4
dryout gap (9.8 days). CAR201 visits end 31 October 2026; curves continue to 14 December.

The wide F062 model band is driven primarily by stellar SED diversity rather
than the WFI02 tile gradient. At EP4 pass 5, the full 16th--84th percentile
width is 33.0 mmag; it remains 27.3 mmag when all 380 valid sources are placed
on a representative tile with median assigned ice thickness but retain their
individual SEDs, and falls to 11.9 mmag when they use the cohort-median SED at
their actual tile assignments. This one-at-a-time counterfactual comparison is
not additive, but indicates that SED variation dominates this spread while
tile-to-tile response variation adds a smaller contribution.

For Tables 8 and 9, define
$\Delta\bar{\ell}_{J-R}=\bar{\ell}_{\mathrm{joint}}-
\bar{\ell}_{\mathrm{RCS-only}}$ as the pure data log-likelihood difference,
excluding priors and regularization; positive values favor the joint fit. CAR201
differences are per valid measurement under the Student-$t$ likelihood, with
reported uncertainties, joint-fit detector scatter, and profiled star/filter
magnitude offsets used consistently between predictions. RCS differences are
per nonreference LED/tile/observation group and equal half the RCS-only minus
joint weighted $\chi^2$.

| Filter | $N$ | No-ice-correction reference NMAD (mmag) | RCS-only fit NMAD (mmag) | Joint-fit NMAD (mmag) | $\Delta\bar{\ell}_{J-R}$/obs |
| --- | ---: | ---: | ---: | ---: | ---: |
| F062 | 4,211 | 13.11 | 6.82 | 6.21 | +0.0816 |
| F087 | 4,206 | 15.00 | 4.56 | 4.32 | +0.0360 |
| F106 | 4,207 | 7.72 | 4.01 | 3.87 | +0.0145 |
| F129 | 4,204 | 20.22 | 3.53 | 3.43 | +0.0103 |
| F158 | 4,207 | 6.68 | 3.57 | 3.47 | +0.0167 |
| F184 | 4,201 | 11.06 | 4.30 | 4.30 | +0.0010 |
| F146 | 4,204 | 3.67 | 2.49 | 2.39 | +0.0174 |
| F213 | 4,205 | 11.17 | 7.70 | 6.41 | +0.2182 |

**Table 8. WFI02 CAR201 residual metrics.** NMAD (mmag) is $1.4826$ times the
median absolute deviation after fitting per-star/filter magnitude offsets.
$\Delta\bar{\ell}_{J-R}$/obs is the joint fit minus the RCS-only fit's
$\nu=4$ Student-$t$ data log likelihood; positive favors the joint fit.
Both predictions use the same
roll-adjusted photometry and reported photometric uncertainties, with the
detector-level excess photometric scatter held at its joint-fit estimate.
Magnitude offsets are profiled separately for each fit. Improvement counts are
evaluated from unrounded NMAD values.

| LED/filter | Nonreference groups | RCS-only fit $\chi^2$/group | Joint-fit $\chi^2$/group | $\Delta\bar{\ell}_{J-R}$/group |
| --- | ---: | ---: | ---: | ---: |
| 1/F062 | 40,448 | 0.03863 | 0.03686 | +0.000888 |
| 2/F087 | 40,448 | 0.06092 | 0.04704 | +0.006939 |
| 3/F106 | 40,448 | 0.01650 | 0.01173 | +0.002387 |
| 4/F129 | 39,680 | 0.02292 | 0.02093 | +0.000994 |
| 5/F158 | 38,912 | 0.02231 | 0.01916 | +0.001574 |
| 6/F184 | 37,888 | 0.01177 | 0.00933 | +0.001222 |

**Table 9. WFI02 RCS likelihood by LED.** Values are production-weighted
$\chi^2$/group across 256 tiles, excluding each LED's first reference group.
$\Delta\bar{\ell}_{J-R}$ is the joint minus the RCS-only fit log likelihood per
group, equal to half the RCS-only fit minus joint-fit weighted $\chi^2$ per
group; positive favors the joint fit.

Across 237,824 nonreference RCS groups on WFI02, weighted $\chi^2$ falls from
6,917.5 to 5,797.2 ($\Delta\log L_{J-R}=+560.1$), improving in all six LEDs.
Across 33,645 CAR201 measurements on WFI02, the joint photometric
log-likelihood gain is $+1,664.7$. Relative to the no-ice-correction reference,
the RCS-only fit lowers NMAD in all eight filters, and the joint fit lowers
NMAD further in all eight WFI02 filters (with F184 improving marginally from
4.303 to 4.300 mmag, tying at two decimal places in Table 8), with the largest
reductions at F213 (17\%) and F062 (9\%); F146 improves by 4\% (0.10 mmag).
Across all detectors, the joint fit also lowers RCS weighted $\chi^2$ in 98 of
108 detector/LED groups, so its broad-band gains do not come at the expense of
the six-band RCS agreement.

The joint fit can also improve the RCS likelihood after Stage 1 because Stage 1
optimizes the RCS-only parameterization, whereas Stage 2 adds detector-shared
complex-reflection modulation and refits the tile histories against both data
sets. The modulation propagates through the finite-width LED integrals, so the
expanded joint model can improve its RCS predictions as well; for WFI02, the
largest gains are in LEDs 2 and 3 (Table 9).

The wavelength pattern in Tables 7 and 8 is consistent with Figure 7, where the
largest departures occur near the blue and red support edges, with smaller
adjustments apparent between LED1 and LED2. F062 extends blueward of LED1,
while F213 lies redward of LED6; these filters add broad-band constraints where
the RCS-only response is extrapolated beyond the LED anchors and show the
largest residual improvements. By contrast, broad
F146 overlaps LED3--LED6, so its integrated response is already anchored by
several RCS bands and averages over local spectral structure; its NMAD changes
by only 0.10 mmag on WFI02. F062 and F213 nevertheless retain the largest WFI02
joint-fit NMADs (6.21 and 6.41 mmag; Table 8). The counterfactual above shows
that SED diversity drives much of F062's spread; uncertain red SED slopes may
also contribute to F213's residual floor because most faint-star SEDs lack
usable 2MASS photometry (Section 2). Direct evaluation across all 4,608 fitted
tiles on both the full 5 nm Stage 2 effective-area support (470--2335 nm) and
the 1 nm packaged export grid (475--2350 nm, 1,876 wavelengths) confirms that
the modulated optical boundary remains strictly passive everywhere, with
$\max|r_{\mathrm{mod}}|=0.702$, $\max|r_{\mathrm{int}}|=0.684$, and
$P_{\mathrm{sub}}^{\mathrm{ice,mod}}\in[0.454,1.000]$.

![Figure 7. Effect of joint-fit spectral modulation on the ice-free WFI02 tile-135 complex reflection.](./figures/wfi02_tile135_complex_reflectance.png)

**Figure 7. Effect of joint-fit spectral modulation on the ice-free complex
reflection.** The panels show the amplitude and unwrapped phase of the ice-free
reflection for representative WFI02 tile 135, for the RCS-only fit (blue dashed)
and the joint fit after spectral modulation (orange). Both use the optical
state fitted by the RCS-only fit. The joint modulation multiplies the
unmodulated ice-free reflection by
$\exp[g(\lambda)+i\phi(\lambda)]$. The
horizontal axes show reciprocal wavelength and wavelength over the 470--2335 nm
effective-area support. The phase branches are aligned at the longest
wavelength, retaining the fitted phase shift. Both curves are MAP spectra of
the ice-free reflection.

**Detector-level excess photometric scatter.** Across the 18 detectors, fitted
$\sigma_{\mathrm{det},D}$ has a median of 0.41 mmag (range 0.002--3.09; Table
A3). For comparison, the per-detector median reported error has an array median
of 3.35 mmag (3.21--3.42), and the per-detector median joint-fit filter NMAD
has an array median of 3.52 mmag (3.33--4.73). Nine excess scales are below
0.1 mmag; WFI01's 3.09 mmag is 92\% of its reported-error median and 65\% of
its median filter NMAD. Across detectors, $\sigma_{\mathrm{det},D}$ tracks the
median filter NMAD (Spearman $\rho=0.81$), but not the reported-error median
($\rho=0.27$). This fitted Student-$t$ scale is not a residual RMS; estimated
from the same residuals, it captures unexplained width but cannot distinguish
intrinsic stellar variability from visit/detector systematics or residual model
error. The two largest scales occur on WFI01 and WFI10, which also have the
thickest modeled ice; this correspondence is descriptive and does not establish
a causal link.

## 7. Discussion

### 7.1 Physical Interpretation of the Post-Decon4 Rate Reduction

Across the first three commissioning intervals—separated only by brief
decontaminations—array-mean deposition declined gradually by roughly
1.0 nm/day (~10%) per interval, from 10.0 to 9.1 and 8.0 nm/day (Table 5).
Following the extended Decon4 dryout, the mean rate dropped sharply by 31%
($-2.5$ nm/day) to 5.5 nm/day (4.9--6.3 nm/day across detectors; Table A4).
Two features of the post-Decon4 behavior stand out: (i) the step reduction is
more than twice the gradual interval-to-interval decline seen after brief
decontaminations, and (ii) every detector's segment-average rate scales down by
nearly the same fraction (29.8%--33.2% across all 18 detectors, median 31.3%;
Table A4), preserving the focal-plane spatial pattern (Spearman $\rho=0.92$
between Segment 3 and Segment 4 detector mean rates).

The nearly uniform fractional reduction across detectors, together with the
preservation of the focal-plane spatial pattern, is consistent with a
substantial reduction in the volatile supply to the focal plane under broadly
unchanged molecular-transport geometry. Depletion of a local volatile reservoir
during the extended dryout provides a plausible explanation for this behavior,
although a common multiplicative change in deposition efficiency or thermal
conditions—as well as the shorter post-dryout interval, delayed monitoring
resumption, and ongoing intra-segment rate decay—complicate a unique causal
attribution. For example, because the median instantaneous rate within Segment 3
already declined to 6.7 nm/day by day 20 (compared with 6.1 nm/day at day 14 of
Segment 4, a 9% difference across unequal elapsed times; Table 5), the 31%
figure should be interpreted as a comparison of full segment averages rather
than an isolated measurement of dryout efficiency. By contrast, the absence of
an early post-reset surge in the Segment 4 rate curve (5.3 nm/day at $+0.5$ days
after the first post-dryout observation, versus 15.2 and 11.8 nm/day after
Decon2 and Decon3) cannot be attributed to the dryout alone: because RCS
monitoring resumed only after roughly three days of accumulation (~20.5 nm
starting thickness), any brief post-reset surge would normally have ended
before the first Segment 4 epoch. Within Segment 4 itself, the median
instantaneous rate rises modestly from 5.3 nm/day at $+0.5$ days to 5.8 nm/day
at $+7$ days and 6.1 nm/day at $+14$ days rather than decaying monotonically.
Over this shorter 15.5-day post-dryout baseline (72 RCS groups per tile versus
264--384 in Segments 2--3), that mild upward drift could reflect gradual
re-equilibration of slower, more distant outgassing sources into the cavity,
residual thermal settling, or endpoint leverage in the unregularized
trajectory; longer post-dryout monitoring is needed to distinguish a steady
~5.5--6 nm/day plateau from continued secular decay.

### 7.2 Impacts on GBTDS Microlensing Photometry

The Galactic Bulge Time-Domain Survey (GBTDS) is one of Roman's Core Community
Surveys, designed to conduct a census of cold bound exoplanets and
free-floating planets through gravitational microlensing (Penny et al. 2019;
Johnson et al. 2020; Roman Observations Time Allocation Committee & Core
Community Survey Definition Committees 2025). In the approved ROTAC survey
design, Roman monitors Galactic bulge fields across six high-cadence seasons of
70.5 days each (68.5 days in the first season, within the roughly 72-day bulge
visibility windows), combining roughly 12-minute monitoring in the wide F146
filter with lower-cadence
color observations in F087 and F213, with expected yields of roughly 1,400
bound exoplanets (Penny et al. 2019) alongside hundreds of free-floating planet
detections (Johnson et al. 2020). The commissioning ice-deposition results
presented here affect the GBTDS on two fronts: photometric modeling of
individual microlensing events and mid-season decontamination scheduling.

Accurate microlensing light-curve analysis requires modeling or removing the
thin-film ice response across both the primary wide band and the interleaved
color bands. Although the broad F146 bandpass averages over
wavelength-dependent variations in the thin-film response and exhibits a smaller
median ice-induced excursion than the narrower filters (roughly 10 mmag on
WFI02; Figure 6, Table 8), millimagnitude time-dependent trends can still
distort subtle planetary anomalies or long-timescale parallax signals.
Meanwhile, the GBTDS color filters F087 and F213 exhibit substantially larger
ice-induced magnitude shifts (tens of millimagnitudes; Figure 6), directly
affecting the multi-band color measurements used to characterize the source
star and infer the angular Einstein radius.

Correcting thin-film ice on a microlensing event is fundamentally more complex
than correcting an isolated, constant-brightness star. As demonstrated by the
F062 counterfactual comparison in Section 6.4, the integrated ice response
depends strongly on the target's spectral energy distribution (SED). In crowded
Galactic bulge fields, however, the measured flux of a microlensing target is
generally a blend of multiple light sources: the magnified background source
star together with unmagnified blend light from the lens itself, possible
companions to the source or lens, and unrelated neighboring stars. Because only
the source star is magnified by the time-varying magnification $A(t)$, the
relative contribution of the source and blend components changes continuously
over the course of the event. Whenever the source and blend have different
colors or extinctions, the target's effective composite SED evolves with time.
A static, single-star ice correction can therefore introduce time-dependent
residuals in blended microlensing light curves, particularly when the source
and blend have substantially different SEDs; applying the wavelength-dependent
ice transmission separately to the magnified and unmagnified spectral
components—or incorporating it directly into the microlensing forward
model—avoids this bias.

### 7.3 Mid-Season Decontamination Scheduling and Survey Yields

The measured commissioning deposition rates also place tight constraints on
season-long GBTDS operations. Because each standard high-cadence bulge season
lasts 70.5 days (68.5 days in the first season), keeping every detector tile
below the nominal 300 nm operational limit over a full season without a
mid-season decontamination requires a mean deposition rate below roughly
$300\,\mathrm{nm}/70.5\,\mathrm{days} \approx 4.3\,\mathrm{nm/day}$ (near
4 nm/day) even if the focal plane starts free of ice, and lower still if
residual ice remains after the pre-season decontamination (the fitted median
starting thickness following Decon3 was 49.6 nm, while the 20.5 nm median at
the first post-Decon4 observation is consistent with roughly three days of
accumulation before RCS monitoring resumed, though neither value separates
residual ice from early redeposition). At the pre-dryout
commissioning rates (segment averages of 8.0--10.0 nm/day; Table 5), the
thickest detectors would cross the 300 nm operational limit roughly halfway
through a 70.5-day season—consistent with the fitted thicknesses exceeding the
nominal limit on parts of the focal plane by 18 November, 29 days after
Decon3—requiring at least one mid-season decontamination event.

The extended Decon4 dryout substantially improves this outlook. Following the
extended Decon4 dryout, the array-mean deposition rate was 31% lower than in
the preceding interval (5.5 versus 8.0 nm/day; 4.9--6.3 nm/day across
detectors, Table A4), consistent with a reduction in the volatile supply
reaching the focal plane (Section 7.1).
Even so, the immediate post-Decon4 rates have not yet reached the single-season
threshold on the fastest-accumulating detectors: starting from zero ice, WFI01
at 6.3 nm/day (Table A4) would still reach 300 nm in roughly 48 days (or ~44--45 days if
~20 nm of initial ice is present), whereas the slowest detector (WFI06) at 4.9 nm/day
would reach ~300 nm near 61 days. Avoiding mid-season decontaminations across a
full 70.5-day GBTDS season therefore still requires roughly another ~30%
reduction on the thickest detectors (from 6.3 down to $\lesssim 4.3$ nm/day, or
lower if residual starting ice remains). Whether continued secular outgassing
decay between commissioning and routine science operations—or a further
extended dryout—achieves that additional reduction remains a key operational
question, particularly given that Segment 4 spans only 15.5 days and shows a
mild rise from 5.3 to 6.1 nm/day over days $+0.5$ to $+14$ rather than an
immediate downward trend.

If a mid-season decontamination remains necessary during GBTDS, the event
together with its associated thermal settling and re-cooling period would
create a multi-day gap in high-cadence bulge monitoring. Such gaps reduce
sensitivity to short-duration planetary signals and free-floating planet events
and can disrupt coverage near the peaks of ongoing microlensing events,
directly affecting the survey's exoplanet yields (Penny et al. 2019; Johnson et
al. 2020) in a manner that has not yet been quantified.

## 8. Conclusions

The two-stage analysis combines high-cadence RCS constraints on ice evolution
with broad-band stellar constraints on detector response between and beyond the
LED bands. The commissioning results have five main implications:

1. **Spatially varying deposition, operational margin, and the extended dryout.**
   Before Decon4, segment-average deposition declined gradually from 10.0 to
   9.1 and 8.0 nm/day (Table 5), reaching a pre-dryout maximum of 314.0 nm on
   WFI10 (with 802 of 4,608 tiles across 10 upper/central detectors above the
   nominal 300 nm limit for fixed $n_{\mathrm{ice}}=1.25$) after a median
   post-Decon3 starting thickness of 49.6 nm. Following the extended Decon4
   dryout, the mean rate fell 31% to 5.5 nm/day (4.9--6.3 nm/day), scaling down
   by 30%--33% across all 18 detectors while preserving the focal-plane spatial
   hierarchy (Spearman $\rho=0.92$)—behavior consistent with a substantial
   reduction in volatile supply under broadly unchanged transport geometry
   (Section 7.1). The RCS-only and joint ice histories agree closely across all
   4,608 tiles (Table 6).
2. **External validation of thin-film physics.** Conditional on the adopted
   photometric nuisance corrections (roll adjustment and profiled star/filter
   baselines), the RCS-only optical model—carrying forward both its
   wavelength-dependent thin-film response and fixed Stage 1 reset-grey
   offsets—lowers CAR201 NMAD in all 144 detector/filter combinations relative
   to zero modeled ice and grey offset, with median reductions of 80.8% in
   F129, 76.3% in F087, and 38.5%--61.0% in the remaining six filters
   (Table 7; covering CAR201 observations through 31 October 2026).
3. **Broad-band extrapolation.** The joint fit lowers CAR201
   NMAD further in 132 of 144 detector/filter combinations (unrounded) and RCS
   weighted $\chi^2$ in 98 of 108 detector/LED groups. The largest median
   additional NMAD reductions occur in F213 (14.0%) and F062 (13.3%), whose
   bandpasses extend beyond the red and blue LED anchors.
4. **Galactic Bulge Time-Domain Survey impacts.** The 31% lower post-Decon4
   segment-average rate moves Roman substantially closer to the ~4.3 nm/day
   threshold needed to complete a 70.5-day GBTDS season without mid-season
   decontaminations, extending the estimated clean-start time to 300 nm on the
   fastest detector (WFI01; Table A4) from ~33 days to ~48 days. Avoiding
   mid-season interruptions—and their unquantified impact on exoplanet
   yields—still requires roughly another ~30% rate decline from secular
   outgassing decay or additional dryouts. In microlensing light curves,
   blending of magnified source and unmagnified background or lens light
   creates a time-varying composite SED that can introduce time-dependent
   residuals under a static single-star correction, motivating component-level
   or joint ice modeling.
5. **Limitations and independent validation.** Stellar predictions use
   posterior-median SEDs without propagating the full spectral-parameter
   covariance, and the remaining millimagnitude residuals are not calibrated
   prediction intervals. CAR192 (Program 1042) WFI slitless prism
   spectrophotometry, covering roughly 750--1800 nm, is a natural held-out test
   of the inter-LED spectral modulation and reconstructed ice histories when
   those data are reduced; it does not enter the fits presented here.

## Data Availability

- Roman WFI calibrated image products and observation metadata: [MAST](https://mast.stsci.edu/).
- CAR190/Program 1039 and CAR216/Program 1063 calibrated RCS exposures: Level-2 products listed in the [MAST](https://mast.stsci.edu/) exposure catalogue.
- CAR201/Program 1043 Level-2 WFI images are available from [MAST](https://mast.stsci.edu/); the commissioning forced-aperture photometry catalogs and stellar SED grids used in the joint fit are available from the authors upon request.
- Detector-specific WFI effective areas: [Roman Space Telescope technical-information repository, revision `14a9b0c98b0da723d0f2e4c6277956183c1fdd06`](https://github.com/RomanSpaceTelescope/roman-technical-information/tree/14a9b0c98b0da723d0f2e4c6277956183c1fdd06).
- RCS LED spectral-energy distributions: relative output measurements transcribed from the 2024-Oct-25 `sRCS_PersonalityTable.xlsx`, “LED Spectrum” sheet, into the [public Roman WFI technical-information ECSV](https://github.com/RomanSpaceTelescope/roman-technical-information/blob/ff3bcfea58b5693169d7c30fa71dc90fc8346ea3/roman_technical_information/data/WideFieldInstrument/RelativeCalibrationSystem/WFI_RCS_LEDP_spectral_energy_distribution.ecsv) ([data review PR #93](https://github.com/RomanSpaceTelescope/roman-technical-information/pull/93)).

## Acknowledgements

We thank everyone involved in Roman commissioning analysis for their support.
We are especially grateful to Chris Hirata and Nihar Dalal for helpful
discussions about TMM optical models; Eric Switzer for helpful discussions
about modeling complex reflectance at the ice/antireflection-coating boundary;
Maxime Rizzo for advice on ACM-step and photodiode corrections to the data; Tim
Brandt for advice on temperature-dependent sensitivity corrections; Tathagata
Pal for providing stellar SEDs for comparison; and Zane Penella for providing
CAR201 stellar photometry for comparison.

## References

- Allard, F., Homeier, D., Freytag, B., & Sharp, C. M. 2012, “Atmospheres From Very Low-Mass Stars to Extrasolar Planets,” *EAS Publications Series*, 57, 3 ([doi:10.1051/eas/1257001](https://doi.org/10.1051/eas/1257001)).
- Cromey, B. M., Sabatke, D. S., Finch, T., et al. 2025, “Roman Wide Field Instrument Optomechanical Assembly Performance Summary,” *Journal of Astronomical Telescopes, Instruments, and Systems*, 11, 044001 ([doi:10.1117/1.JATIS.11.4.044001](https://doi.org/10.1117/1.JATIS.11.4.044001)).
- Fitzpatrick, E. L. 1999, “Correcting for the Effects of Interstellar Extinction,” *Publications of the Astronomical Society of the Pacific*, 111, 63 ([doi:10.1086/316293](https://doi.org/10.1086/316293)).
- Flewelling, H. A., Magnier, E. A., Chambers, K. C., et al. 2020, “The Pan-STARRS1 Database and Data Products,” *The Astrophysical Journal Supplement Series*, 251, 7 ([doi:10.3847/1538-4365/abb82d](https://doi.org/10.3847/1538-4365/abb82d)).
- Foreman-Mackey, D., Hogg, D. W., Lang, D., & Goodman, J. 2013, “emcee: The MCMC Hammer,” *Publications of the Astronomical Society of the Pacific*, 125, 306 ([doi:10.1086/670067](https://doi.org/10.1086/670067)).
- Gaia Collaboration, Brown, A. G. A., Vallenari, A., et al. 2021, “Gaia Early Data Release 3: Summary of the Contents and Survey Properties,” *Astronomy & Astrophysics*, 649, A1 ([doi:10.1051/0004-6361/202039657](https://doi.org/10.1051/0004-6361/202039657)).
- Gaia Collaboration, Vallenari, A., Brown, A. G. A., et al. 2023, “Gaia Data Release 3: Summary of the Content and Survey Properties,” *Astronomy & Astrophysics*, 674, A1 ([doi:10.1051/0004-6361/202243940](https://doi.org/10.1051/0004-6361/202243940)).
- Husser, T.-O., Wende-von Berg, S., Dreizler, S., Homeier, D., Reiners, A., Barman, T., & Hauschildt, P. H. 2013, “A New Extensive Library of PHOENIX Stellar Atmospheres and Synthetic Spectra,” *Astronomy & Astrophysics*, 553, A6 ([doi:10.1051/0004-6361/201219058](https://doi.org/10.1051/0004-6361/201219058)).
- Johnson, S. A., Penny, M., Gaudi, B. S., et al. 2020, “Predictions of the Nancy Grace Roman Space Telescope Galactic Exoplanet Survey. II. Free-Floating Planet Detection Rates,” *The Astronomical Journal*, 160, 123 ([doi:10.3847/1538-3881/aba75b](https://doi.org/10.3847/1538-3881/aba75b)).
- Mastrapa, R. M. E., Sandford, S. A., Roush, T. L., Cruikshank, D. P., & Dalle Ore, C. M. 2008, “Optical Constants of Amorphous and Crystalline $\mathrm{H_2O}$-Ice in the Near Infrared from 1.1 to 2.6 $\mu$m,” *Icarus*, 197, 307 ([doi:10.1016/j.icarus.2008.04.008](https://doi.org/10.1016/j.icarus.2008.04.008)).
- Mouzali, S. 2015, “Modélisation spectrale des matrices de détection infrarouge en HgCdTe : application à un micro-spectromètre,” Ph.D. thesis, Université Paris-Saclay / ONERA (`tel-01281981`).
- Penny, M. T., Gaudi, B. S., Kerins, E., et al. 2019, “Predictions of the WFIRST Microlensing Survey. I. Bound Planet Detection Rates,” *The Astrophysical Journal Supplement Series*, 241, 3 ([doi:10.3847/1538-4365/aafb69](https://doi.org/10.3847/1538-4365/aafb69)).
- Roman Observations Time Allocation Committee & Core Community Survey Definition Committees 2025, “Roman Observations Time Allocation Committee: Final Report and Recommendations,” arXiv:2505.10574 ([doi:10.48550/arXiv.2505.10574](https://doi.org/10.48550/arXiv.2505.10574)).
- Schlieder, J. E., Barclay, T., Barnes, A., et al. 2024, “Survey Science with the Nancy Grace Roman Space Telescope Wide Field Instrument,” *Proceedings of SPIE*, 13092, 130920S ([doi:10.1117/12.3020622](https://doi.org/10.1117/12.3020622)).
- Skrutskie, M. F., Cutri, R. M., Stiening, R., et al. 2006, “The Two Micron All Sky Survey (2MASS),” *The Astronomical Journal*, 131, 1163 ([doi:10.1086/498708](https://doi.org/10.1086/498708)).
- Speagle, J. S. 2020, “dynesty: A Dynamic Nested Sampling Package for Estimating Bayesian Posteriors and Evidences,” *Monthly Notices of the Royal Astronomical Society*, 493, 3132 ([doi:10.1093/mnras/staa278](https://doi.org/10.1093/mnras/staa278)).
- Westley, M. S., Baratta, G. A., & Baragiola, R. A. 1998, “Density and Index of Refraction of Water Ice Films Vapor Deposited at Low Temperatures,” *The Journal of Chemical Physics*, 108, 3321 ([doi:10.1063/1.475730](https://doi.org/10.1063/1.475730)).

\clearpage

## Appendix A. Detector Comparison: RCS-only and Joint Fits

The likelihood convention defined above applies throughout this appendix; a
positive $\Delta\bar{\ell}_{J-R}$ favors the joint fit. Pooled mean CAR201
log-likelihood gains are largest in F213 (+0.165) and F062 (+0.145), followed
by F087 (+0.061). For WFI02, the mean CAR201 log-likelihood gain per measurement lies below
the detector median (ranking 14th of 18; total gain ranks 12th of 18), whereas
the mean RCS log-likelihood gain per group ranks first of 18 (1.72 times the
median), with NMAD improving in all eight filters and weighted $\chi^2$
improving in all six LEDs.

| Detector | Filter | $N$ | No-ice-correction NMAD (mmag) | RCS-only fit NMAD (mmag) | Joint-fit NMAD (mmag) | $\Delta\bar{\ell}_{J-R}$/obs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WFI01 | F062 | 4,597 | 14.95 | 10.78 | 7.52 | +0.38251 |
|  | F087 | 4,601 | 33.86 | 5.29 | 5.02 | +0.03245 |
|  | F106 | 4,603 | 5.70 | 4.47 | 4.43 | +0.00907 |
|  | F129 | 4,605 | 17.46 | 4.45 | 4.32 | +0.01586 |
|  | F146 | 4,601 | 7.09 | 3.03 | 2.97 | +0.01104 |
|  | F158 | 4,604 | 12.00 | 4.21 | 4.15 | +0.01488 |
|  | F184 | 4,604 | 8.49 | 5.39 | 5.45 | -0.00160 |
|  | F213 | 4,604 | 16.19 | 7.44 | 6.92 | +0.07098 |
| WFI02 | F062 | 4,211 | 13.11 | 6.82 | 6.21 | +0.08156 |
|  | F087 | 4,206 | 15.00 | 4.56 | 4.32 | +0.03598 |
|  | F106 | 4,207 | 7.72 | 4.01 | 3.87 | +0.01446 |
|  | F129 | 4,204 | 20.22 | 3.53 | 3.43 | +0.01035 |
|  | F146 | 4,204 | 3.67 | 2.49 | 2.39 | +0.01742 |
|  | F158 | 4,207 | 6.68 | 3.57 | 3.47 | +0.01673 |
|  | F184 | 4,201 | 11.06 | 4.30 | 4.30 | +0.00102 |
|  | F213 | 4,205 | 11.17 | 7.70 | 6.41 | +0.21822 |
| WFI03 | F062 | 4,576 | 8.98 | 6.09 | 5.48 | +0.07126 |
|  | F087 | 4,574 | 12.00 | 4.41 | 3.78 | +0.12426 |
|  | F106 | 4,566 | 4.45 | 3.27 | 3.29 | +0.00034 |
|  | F129 | 4,562 | 15.34 | 3.22 | 3.10 | +0.01845 |
|  | F146 | 4,552 | 3.06 | 2.06 | 2.09 | +0.00483 |
|  | F158 | 4,556 | 4.89 | 3.00 | 3.00 | +0.00554 |
|  | F184 | 4,564 | 9.97 | 4.30 | 4.07 | +0.04563 |
|  | F213 | 4,573 | 8.84 | 7.53 | 6.04 | +0.26497 |
| WFI04 | F062 | 4,568 | 12.84 | 6.88 | 6.00 | +0.11541 |
|  | F087 | 4,564 | 23.42 | 4.21 | 4.14 | +0.01603 |
|  | F106 | 4,564 | 7.85 | 3.60 | 3.35 | +0.03936 |
|  | F129 | 4,568 | 17.45 | 3.47 | 3.28 | +0.02715 |
|  | F146 | 4,549 | 3.33 | 2.37 | 2.18 | +0.05010 |
|  | F158 | 4,560 | 6.56 | 3.28 | 3.18 | +0.03073 |
|  | F184 | 4,560 | 10.10 | 3.95 | 3.91 | -0.00253 |
|  | F213 | 4,556 | 12.83 | 6.67 | 5.55 | +0.19307 |
| WFI05 | F062 | 4,240 | 10.66 | 6.44 | 5.55 | +0.12744 |
|  | F087 | 4,247 | 21.09 | 3.77 | 3.63 | +0.03476 |
|  | F106 | 4,250 | 6.28 | 3.42 | 3.43 | +0.01258 |
|  | F129 | 4,248 | 16.75 | 3.06 | 2.99 | +0.00781 |
|  | F146 | 4,245 | 3.35 | 2.03 | 1.98 | +0.02011 |
|  | F158 | 4,250 | 5.98 | 2.95 | 2.87 | +0.01999 |
|  | F184 | 4,246 | 9.20 | 3.93 | 3.89 | +0.00641 |
|  | F213 | 4,249 | 11.59 | 6.64 | 5.57 | +0.19786 |
| WFI06 | F062 | 4,468 | 9.74 | 6.51 | 5.32 | +0.14591 |
|  | F087 | 4,482 | 11.60 | 4.75 | 3.73 | +0.19520 |
|  | F106 | 4,485 | 4.41 | 3.30 | 3.28 | +0.01112 |
|  | F129 | 4,493 | 16.84 | 3.43 | 3.20 | +0.06303 |
|  | F146 | 4,492 | 3.73 | 2.20 | 2.13 | +0.04965 |
|  | F158 | 4,498 | 5.04 | 2.98 | 2.91 | +0.01587 |
|  | F184 | 4,492 | 12.18 | 3.99 | 3.72 | +0.04203 |
|  | F213 | 4,492 | 9.92 | 7.07 | 5.62 | +0.29052 |
| WFI07 | F062 | 3,800 | 11.21 | 7.16 | 5.83 | +0.19626 |
|  | F087 | 3,818 | 23.88 | 3.91 | 3.80 | +0.02471 |
|  | F106 | 3,806 | 5.57 | 3.29 | 3.22 | +0.03744 |
|  | F129 | 3,787 | 15.32 | 3.10 | 3.02 | +0.02111 |
|  | F146 | 3,779 | 3.53 | 2.00 | 1.93 | +0.03580 |
|  | F158 | 3,771 | 6.96 | 3.00 | 2.90 | +0.02906 |
|  | F184 | 3,792 | 7.42 | 3.83 | 3.78 | +0.01009 |
|  | F213 | 3,805 | 11.71 | 6.16 | 5.37 | +0.15606 |
| WFI08 | F062 | 4,454 | 9.39 | 6.02 | 5.26 | +0.10798 |
|  | F087 | 4,462 | 15.48 | 3.93 | 3.76 | +0.02484 |
|  | F106 | 4,463 | 5.48 | 3.28 | 3.25 | +0.00766 |
|  | F129 | 4,463 | 16.78 | 3.09 | 3.06 | +0.01576 |
|  | F146 | 4,459 | 3.47 | 2.02 | 2.00 | +0.01122 |
|  | F158 | 4,460 | 6.27 | 2.92 | 2.87 | +0.01401 |
|  | F184 | 4,460 | 10.79 | 3.75 | 3.78 | +0.01497 |
|  | F213 | 4,460 | 12.47 | 6.76 | 5.27 | +0.27133 |
| WFI09 | F062 | 3,157 | 10.52 | 5.79 | 5.28 | +0.08300 |
|  | F087 | 3,156 | 18.56 | 4.15 | 3.53 | +0.09945 |
|  | F106 | 3,155 | 4.89 | 3.22 | 3.24 | -0.00518 |
|  | F129 | 3,159 | 14.51 | 3.12 | 3.01 | +0.02816 |
|  | F146 | 3,153 | 3.70 | 1.96 | 1.91 | +0.03006 |
|  | F158 | 3,152 | 6.43 | 2.85 | 2.76 | +0.01404 |
|  | F184 | 3,144 | 8.57 | 3.71 | 3.66 | +0.00734 |
|  | F213 | 3,155 | 9.69 | 6.35 | 5.49 | +0.15571 |
| WFI10 | F062 | 4,436 | 12.66 | 7.93 | 6.71 | +0.14070 |
|  | F087 | 4,441 | 24.63 | 4.79 | 4.68 | +0.01204 |
|  | F106 | 4,439 | 7.88 | 4.41 | 4.34 | +0.01176 |
|  | F129 | 4,435 | 20.03 | 4.19 | 4.09 | +0.01200 |
|  | F146 | 4,440 | 4.62 | 3.07 | 2.94 | +0.02590 |
|  | F158 | 4,440 | 7.78 | 4.16 | 3.99 | +0.01915 |
|  | F184 | 4,442 | 13.32 | 5.44 | 5.11 | +0.04537 |
|  | F213 | 4,448 | 17.22 | 6.53 | 6.08 | +0.05138 |
| WFI11 | F062 | 4,111 | 11.14 | 6.62 | 5.89 | +0.08221 |
|  | F087 | 4,111 | 17.00 | 4.38 | 4.21 | +0.02515 |
|  | F106 | 4,109 | 6.01 | 3.57 | 3.57 | +0.00229 |
|  | F129 | 4,114 | 18.77 | 3.36 | 3.29 | +0.00991 |
|  | F146 | 4,112 | 3.32 | 2.32 | 2.29 | +0.00868 |
|  | F158 | 4,110 | 5.93 | 3.29 | 3.23 | +0.01827 |
|  | F184 | 4,107 | 12.75 | 4.21 | 4.27 | -0.00539 |
|  | F213 | 4,104 | 12.26 | 7.08 | 5.52 | +0.23602 |
| WFI12 | F062 | 4,448 | 9.84 | 5.94 | 5.40 | +0.08382 |
|  | F087 | 4,448 | 17.99 | 4.44 | 3.70 | +0.17513 |
|  | F106 | 4,450 | 5.79 | 3.17 | 3.16 | -0.00250 |
|  | F129 | 4,452 | 15.00 | 3.01 | 2.99 | +0.00967 |
|  | F146 | 4,453 | 2.94 | 2.00 | 2.00 | +0.00090 |
|  | F158 | 4,457 | 5.49 | 2.83 | 2.80 | +0.00945 |
|  | F184 | 4,457 | 9.73 | 3.58 | 3.60 | +0.00699 |
|  | F213 | 4,455 | 10.18 | 6.00 | 5.08 | +0.16501 |
| WFI13 | F062 | 4,137 | 11.79 | 6.55 | 5.73 | +0.09588 |
|  | F087 | 4,134 | 14.62 | 3.99 | 3.92 | +0.01883 |
|  | F106 | 4,118 | 5.76 | 3.41 | 3.35 | +0.01113 |
|  | F129 | 4,122 | 20.97 | 3.39 | 3.30 | +0.02083 |
|  | F146 | 4,110 | 3.57 | 2.30 | 2.22 | +0.02889 |
|  | F158 | 4,123 | 5.65 | 3.32 | 3.20 | +0.03547 |
|  | F184 | 4,125 | 13.51 | 3.97 | 3.87 | +0.01284 |
|  | F213 | 4,124 | 15.13 | 5.86 | 5.20 | +0.10716 |
| WFI14 | F062 | 4,174 | 11.58 | 6.65 | 5.63 | +0.12305 |
|  | F087 | 4,174 | 14.80 | 4.13 | 3.76 | +0.06715 |
|  | F106 | 4,179 | 7.29 | 3.51 | 3.40 | +0.02172 |
|  | F129 | 4,178 | 19.30 | 2.96 | 2.94 | +0.01455 |
|  | F146 | 4,174 | 2.95 | 2.01 | 1.90 | +0.04266 |
|  | F158 | 4,178 | 5.85 | 3.08 | 2.94 | +0.02686 |
|  | F184 | 4,187 | 12.14 | 4.11 | 3.96 | +0.02461 |
|  | F213 | 4,182 | 13.46 | 5.52 | 4.89 | +0.10025 |
| WFI15 | F062 | 4,352 | 8.41 | 5.84 | 5.44 | +0.04337 |
|  | F087 | 4,349 | 14.29 | 4.00 | 3.74 | +0.05318 |
|  | F106 | 4,350 | 4.77 | 3.20 | 3.17 | +0.00302 |
|  | F129 | 4,335 | 17.31 | 3.08 | 2.95 | +0.03007 |
|  | F146 | 4,331 | 3.82 | 2.04 | 2.03 | +0.00632 |
|  | F158 | 4,334 | 4.61 | 2.89 | 2.81 | +0.01388 |
|  | F184 | 4,324 | 13.39 | 3.83 | 3.84 | +0.00143 |
|  | F213 | 4,326 | 11.90 | 5.82 | 4.97 | +0.16540 |
| WFI16 | F062 | 4,435 | 10.36 | 5.89 | 4.99 | +0.12415 |
|  | F087 | 4,424 | 18.98 | 3.68 | 3.46 | +0.03662 |
|  | F106 | 4,431 | 4.33 | 3.23 | 3.19 | +0.01478 |
|  | F129 | 4,430 | 19.16 | 2.99 | 2.85 | +0.02902 |
|  | F146 | 4,430 | 4.12 | 2.02 | 1.93 | +0.04512 |
|  | F158 | 4,430 | 5.35 | 3.07 | 2.80 | +0.06346 |
|  | F184 | 4,424 | 12.93 | 3.69 | 3.71 | +0.00105 |
|  | F213 | 4,422 | 15.00 | 6.05 | 5.25 | +0.14464 |
| WFI17 | F062 | 3,926 | 9.44 | 6.73 | 5.16 | +0.23464 |
|  | F087 | 3,923 | 16.31 | 3.69 | 3.63 | +0.03119 |
|  | F106 | 3,925 | 4.10 | 3.30 | 3.30 | +0.00151 |
|  | F129 | 3,925 | 18.72 | 3.00 | 2.90 | +0.01890 |
|  | F146 | 3,917 | 4.66 | 2.12 | 2.06 | +0.01562 |
|  | F158 | 3,925 | 6.12 | 3.02 | 2.92 | +0.02458 |
|  | F184 | 3,927 | 10.05 | 4.00 | 3.91 | +0.00430 |
|  | F213 | 3,923 | 13.54 | 5.77 | 5.27 | +0.08763 |
| WFI18 | F062 | 3,575 | 11.46 | 8.20 | 5.47 | +0.40024 |
|  | F087 | 3,573 | 28.26 | 4.05 | 3.68 | +0.08401 |
|  | F106 | 3,572 | 5.47 | 3.38 | 3.36 | +0.00606 |
|  | F129 | 3,562 | 9.48 | 3.22 | 3.02 | +0.03745 |
|  | F146 | 3,558 | 3.50 | 2.17 | 2.11 | +0.04044 |
|  | F158 | 3,557 | 8.39 | 2.93 | 2.82 | +0.02442 |
|  | F184 | 3,557 | 6.45 | 4.02 | 4.14 | -0.01057 |
|  | F213 | 3,551 | 11.30 | 5.67 | 5.33 | +0.06555 |

**Table A1. CAR201 residual metrics by detector and filter.** Detector labels
appear once at the start of each eight-filter block. NMAD columns are in mmag;
$N$ is the valid measurement count. $\Delta\bar{\ell}_{J-R}$/obs is the joint
fit minus the RCS-only fit's Student-$t$ log likelihood per measurement;
positive favors the joint fit. The same
reported photometric uncertainties and detector-level excess scatter are used
for both predictions, with per-star/filter magnitude offsets profiled
separately. Improvement counts are calculated using unrounded NMAD values.

\clearpage

| Detector | LED | Filter | Nonreference groups | RCS-only fit $\chi^2$/group | Joint-fit $\chi^2$/group | $\Delta\bar{\ell}_{J-R}$/group |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| WFI01 | 1 | F062 | 40,448 | 0.06582 | 0.05660 | +0.004608 |
|  | 2 | F087 | 40,448 | 0.03797 | 0.03419 | +0.001886 |
|  | 3 | F106 | 40,448 | 0.01654 | 0.01610 | +0.000221 |
|  | 4 | F129 | 39,680 | 0.01350 | 0.01266 | +0.000419 |
|  | 5 | F158 | 38,912 | 0.01143 | 0.00957 | +0.000929 |
|  | 6 | F184 | 37,888 | 0.01112 | 0.00838 | +0.001370 |
| WFI02 | 1 | F062 | 40,448 | 0.03863 | 0.03686 | +0.000888 |
|  | 2 | F087 | 40,448 | 0.06092 | 0.04704 | +0.006939 |
|  | 3 | F106 | 40,448 | 0.01650 | 0.01173 | +0.002387 |
|  | 4 | F129 | 39,680 | 0.02292 | 0.02093 | +0.000994 |
|  | 5 | F158 | 38,912 | 0.02231 | 0.01916 | +0.001574 |
|  | 6 | F184 | 37,888 | 0.01177 | 0.00933 | +0.001222 |
| WFI03 | 1 | F062 | 40,448 | 0.02451 | 0.02866 | -0.002078 |
|  | 2 | F087 | 40,448 | 0.04613 | 0.03722 | +0.004453 |
|  | 3 | F106 | 40,448 | 0.01082 | 0.00709 | +0.001866 |
|  | 4 | F129 | 39,680 | 0.01307 | 0.01196 | +0.000557 |
|  | 5 | F158 | 38,912 | 0.01789 | 0.01512 | +0.001386 |
|  | 6 | F184 | 37,888 | 0.01389 | 0.01052 | +0.001689 |
| WFI04 | 1 | F062 | 40,448 | 0.05066 | 0.05221 | -0.000772 |
|  | 2 | F087 | 40,448 | 0.06366 | 0.05241 | +0.005622 |
|  | 3 | F106 | 40,448 | 0.01838 | 0.01525 | +0.001564 |
|  | 4 | F129 | 39,680 | 0.03698 | 0.03155 | +0.002718 |
|  | 5 | F158 | 38,912 | 0.02149 | 0.01973 | +0.000879 |
|  | 6 | F184 | 37,888 | 0.01086 | 0.00996 | +0.000451 |
| WFI05 | 1 | F062 | 40,448 | 0.03973 | 0.03817 | +0.000780 |
|  | 2 | F087 | 40,448 | 0.04511 | 0.03725 | +0.003934 |
|  | 3 | F106 | 40,448 | 0.01573 | 0.01353 | +0.001097 |
|  | 4 | F129 | 39,680 | 0.01943 | 0.01730 | +0.001062 |
|  | 5 | F158 | 38,912 | 0.01507 | 0.01365 | +0.000711 |
|  | 6 | F184 | 37,888 | 0.00995 | 0.00902 | +0.000465 |
| WFI06 | 1 | F062 | 40,448 | 0.05577 | 0.05755 | -0.000890 |
|  | 2 | F087 | 40,448 | 0.04799 | 0.04483 | +0.001584 |
|  | 3 | F106 | 40,448 | 0.01715 | 0.01146 | +0.002846 |
|  | 4 | F129 | 39,680 | 0.02521 | 0.02328 | +0.000963 |
|  | 5 | F158 | 38,912 | 0.02252 | 0.02012 | +0.001200 |
|  | 6 | F184 | 37,888 | 0.01591 | 0.01310 | +0.001403 |
| WFI07 | 1 | F062 | 40,448 | 0.04653 | 0.04181 | +0.002361 |
|  | 2 | F087 | 40,448 | 0.03223 | 0.02465 | +0.003791 |
|  | 3 | F106 | 40,448 | 0.01486 | 0.01365 | +0.000604 |
|  | 4 | F129 | 39,680 | 0.01486 | 0.01433 | +0.000266 |
|  | 5 | F158 | 38,912 | 0.01354 | 0.01213 | +0.000705 |
|  | 6 | F184 | 37,888 | 0.00966 | 0.00873 | +0.000466 |
| WFI08 | 1 | F062 | 40,448 | 0.13445 | 0.13090 | +0.001777 |
|  | 2 | F087 | 40,448 | 0.12466 | 0.11813 | +0.003268 |
|  | 3 | F106 | 40,448 | 0.11946 | 0.11807 | +0.000697 |
|  | 4 | F129 | 39,680 | 0.17789 | 0.17536 | +0.001262 |
|  | 5 | F158 | 38,912 | 0.13391 | 0.13077 | +0.001569 |
|  | 6 | F184 | 37,888 | 0.11831 | 0.11598 | +0.001166 |
| WFI09 | 1 | F062 | 40,448 | 0.04411 | 0.04019 | +0.001958 |
|  | 2 | F087 | 40,448 | 0.04165 | 0.03690 | +0.002374 |
|  | 3 | F106 | 40,448 | 0.01038 | 0.00778 | +0.001301 |
|  | 4 | F129 | 39,680 | 0.01394 | 0.01219 | +0.000879 |
|  | 5 | F158 | 38,912 | 0.01553 | 0.01397 | +0.000777 |
|  | 6 | F184 | 37,888 | 0.01009 | 0.00897 | +0.000559 |
| WFI10 | 1 | F062 | 40,448 | 0.04102 | 0.03552 | +0.002753 |
|  | 2 | F087 | 40,448 | 0.03237 | 0.02140 | +0.005485 |
|  | 3 | F106 | 40,448 | 0.01531 | 0.01317 | +0.001070 |
|  | 4 | F129 | 39,680 | 0.01847 | 0.01717 | +0.000650 |
|  | 5 | F158 | 38,912 | 0.01336 | 0.01161 | +0.000874 |
|  | 6 | F184 | 37,888 | 0.00816 | 0.00633 | +0.000914 |
| WFI11 | 1 | F062 | 40,448 | 0.02570 | 0.02950 | -0.001897 |
|  | 2 | F087 | 40,448 | 0.04950 | 0.03827 | +0.005616 |
|  | 3 | F106 | 40,448 | 0.02132 | 0.01896 | +0.001179 |
|  | 4 | F129 | 39,680 | 0.02690 | 0.02447 | +0.001215 |
|  | 5 | F158 | 38,912 | 0.02021 | 0.01818 | +0.001019 |
|  | 6 | F184 | 37,888 | 0.01808 | 0.01565 | +0.001215 |
| WFI12 | 1 | F062 | 40,448 | 0.03790 | 0.04101 | -0.001557 |
|  | 2 | F087 | 40,448 | 0.05461 | 0.04612 | +0.004250 |
|  | 3 | F106 | 40,448 | 0.01493 | 0.01195 | +0.001492 |
|  | 4 | F129 | 39,680 | 0.03477 | 0.03131 | +0.001731 |
|  | 5 | F158 | 38,912 | 0.02187 | 0.02024 | +0.000817 |
|  | 6 | F184 | 37,888 | 0.01251 | 0.01144 | +0.000538 |
| WFI13 | 1 | F062 | 40,448 | 0.04629 | 0.04758 | -0.000647 |
|  | 2 | F087 | 40,448 | 0.07696 | 0.06103 | +0.007965 |
|  | 3 | F106 | 40,448 | 0.06685 | 0.06295 | +0.001949 |
|  | 4 | F129 | 39,680 | 0.06396 | 0.06267 | +0.000649 |
|  | 5 | F158 | 38,912 | 0.05635 | 0.05322 | +0.001565 |
|  | 6 | F184 | 37,888 | 0.05471 | 0.05031 | +0.002200 |
| WFI14 | 1 | F062 | 40,448 | 0.03554 | 0.03786 | -0.001160 |
|  | 2 | F087 | 40,448 | 0.06083 | 0.04751 | +0.006663 |
|  | 3 | F106 | 40,448 | 0.01585 | 0.01168 | +0.002083 |
|  | 4 | F129 | 39,680 | 0.02190 | 0.01996 | +0.000969 |
|  | 5 | F158 | 38,912 | 0.02128 | 0.01840 | +0.001437 |
|  | 6 | F184 | 37,888 | 0.01373 | 0.01121 | +0.001261 |
| WFI15 | 1 | F062 | 40,448 | 0.02712 | 0.02731 | -0.000093 |
|  | 2 | F087 | 40,448 | 0.03016 | 0.02615 | +0.002006 |
|  | 3 | F106 | 40,448 | 0.01019 | 0.00776 | +0.001214 |
|  | 4 | F129 | 39,680 | 0.01502 | 0.01391 | +0.000554 |
|  | 5 | F158 | 38,912 | 0.01909 | 0.01581 | +0.001638 |
|  | 6 | F184 | 37,888 | 0.01446 | 0.01057 | +0.001943 |
| WFI16 | 1 | F062 | 40,448 | 0.03812 | 0.03936 | -0.000620 |
|  | 2 | F087 | 40,448 | 0.03158 | 0.02394 | +0.003820 |
|  | 3 | F106 | 40,448 | 0.01120 | 0.00814 | +0.001528 |
|  | 4 | F129 | 39,680 | 0.01805 | 0.01705 | +0.000498 |
|  | 5 | F158 | 38,912 | 0.01883 | 0.01768 | +0.000575 |
|  | 6 | F184 | 37,888 | 0.01244 | 0.00849 | +0.001975 |
| WFI17 | 1 | F062 | 40,448 | 0.04681 | 0.04313 | +0.001842 |
|  | 2 | F087 | 40,448 | 0.03394 | 0.02861 | +0.002668 |
|  | 3 | F106 | 40,448 | 0.01514 | 0.01445 | +0.000345 |
|  | 4 | F129 | 39,680 | 0.01902 | 0.01823 | +0.000391 |
|  | 5 | F158 | 38,912 | 0.01646 | 0.01462 | +0.000920 |
|  | 6 | F184 | 37,888 | 0.01018 | 0.00864 | +0.000773 |
| WFI18 | 1 | F062 | 40,448 | 0.10565 | 0.10031 | +0.002668 |
|  | 2 | F087 | 40,448 | 0.16160 | 0.15829 | +0.001655 |
|  | 3 | F106 | 40,448 | 0.07682 | 0.07423 | +0.001296 |
|  | 4 | F129 | 39,680 | 0.06648 | 0.06684 | -0.000180 |
|  | 5 | F158 | 38,912 | 0.05763 | 0.05750 | +0.000067 |
|  | 6 | F184 | 37,888 | 0.05919 | 0.05742 | +0.000883 |

**Table A2. RCS fit comparison by detector, LED, and filter.** The detector
label appears once per six-LED block. Nonreference groups count tile/observation
samples after excluding each LED's first reference observation. The two
$\chi^2$/group columns are production-weighted values for the RCS-only fit and
the joint fit. $\Delta\bar{\ell}_{J-R}$ is the joint minus RCS-only fit log
likelihood per group, equal to half the RCS-only fit minus joint-fit weighted
$\chi^2$ per group; positive favors the joint fit.

Two distinct patterns account for the largest detector-level RCS residuals in
Table A2. On WFI08 (and to a lesser extent WFI13), the elevated detector-wide
weighted $\chi^2$/group is driven by isolated edge tiles rather than a
detector-wide degradation: WFI08's median tile RMS is 0.71 millilog and its
all-LED NMAD is 0.52 millilog, but a single high-residual edge tile (tile 143,
RMS 33.5 millilog) dominates its overall RMSE. By contrast, although WFI18's
CAR201 NMADs are comparable to the array (Table A1), its RCS residuals are
elevated broadly across tiles and all six LEDs (median tile RMS 1.45 millilog;
NMAD 0.97 millilog). Its median valid-pair count is 48,780 per tile/group,
compared with 64,487 for the median of the other 17 detectors, which may
increase group-mean noise. The unweighted RMS of its tile/group mean residuals
rises from 1.41 millilog before elapsed day 60 to 2.32 millilog in late Segment
3 (days 60--77.7) before returning to 1.42 millilog after Decon4; the
diagnostics do not identify a specific hardware defect.

\pagebreak

| Detector | Excess scale ($\sigma_{\mathrm{det},D}$) | Median photometric error | Median filter NMAD |
| --- | ---: | ---: | ---: |
| WFI01 | 3.089 | 3.374 | 4.726 |
| WFI02 | 1.933 | 3.292 | 4.087 |
| WFI03 | 0.907 | 3.363 | 3.534 |
| WFI04 | 1.214 | 3.408 | 3.632 |
| WFI05 | 0.015 | 3.345 | 3.527 |
| WFI06 | 0.914 | 3.329 | 3.501 |
| WFI07 | 0.002 | 3.424 | 3.502 |
| WFI08 | 0.014 | 3.327 | 3.505 |
| WFI09 | 0.012 | 3.293 | 3.385 |
| WFI10 | 2.673 | 3.412 | 4.510 |
| WFI11 | 1.264 | 3.350 | 3.892 |
| WFI12 | 0.033 | 3.205 | 3.378 |
| WFI13 | 1.263 | 3.357 | 3.609 |
| WFI14 | 0.052 | 3.369 | 3.579 |
| WFI15 | 0.019 | 3.366 | 3.455 |
| WFI16 | 0.013 | 3.275 | 3.327 |
| WFI17 | 0.765 | 3.253 | 3.463 |
| WFI18 | 0.045 | 3.283 | 3.520 |

**Table A3. Detector-level excess photometric scales and comparison scatter.** All
values are in mmag. The excess scale is the fitted Student-$t$ scale added in
quadrature to each reported measurement uncertainty. Median photometric error is
calculated over valid observations in that detector's fit sample. Median filter
NMAD is the median of the eight joint-fit filter NMADs in Table A1.

\pagebreak

| Detector | Seg 1 (nm/day) | Seg 2 (nm/day) | Seg 3 (nm/day) | Seg 4 (nm/day) | Seg 3 $\to$ Seg 4 reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| WFI01 | 10.77 | 9.80 | 9.10 | 6.27 | 31.1% |
| WFI02 | 10.55 | 9.51 | 8.39 | 5.60 | 33.2% |
| WFI03 | 9.22 | 8.36 | 7.20 | 4.92 | 31.6% |
| WFI04 | 10.76 | 9.69 | 8.41 | 5.76 | 31.6% |
| WFI05 | 10.29 | 9.34 | 8.14 | 5.55 | 31.8% |
| WFI06 | 9.17 | 8.32 | 7.13 | 4.90 | 31.3% |
| WFI07 | 9.97 | 9.18 | 8.27 | 5.74 | 30.5% |
| WFI08 | 9.87 | 9.05 | 8.10 | 5.55 | 31.4% |
| WFI09 | 9.22 | 8.42 | 7.29 | 4.98 | 31.7% |
| WFI10 | 10.90 | 9.89 | 8.88 | 6.14 | 30.8% |
| WFI11 | 10.50 | 9.49 | 8.15 | 5.63 | 31.0% |
| WFI12 | 9.10 | 8.22 | 7.01 | 4.92 | 29.8% |
| WFI13 | 10.83 | 9.81 | 8.61 | 5.81 | 32.6% |
| WFI14 | 10.36 | 9.40 | 8.25 | 5.55 | 32.8% |
| WFI15 | 9.30 | 8.42 | 7.21 | 5.04 | 30.1% |
| WFI16 | 10.13 | 9.15 | 8.07 | 5.54 | 31.3% |
| WFI17 | 9.99 | 9.07 | 8.06 | 5.63 | 30.1% |
| WFI18 | 9.24 | 8.49 | 7.89 | 5.51 | 30.1% |
| **Array mean** | **10.01** | **9.09** | **8.01** | **5.50** | **31.3%** |

**Table A4. Detector-level segment-average ice-deposition rates from the final
joint model.** Each entry is the mean of the 256 tile-wise thickness slopes
between the first and last RCS nodes of that segment (durations 11.3, 24.7,
29.0, and 15.5 days for Segments 1--4, respectively). The rightmost column
reports the fractional reduction from Segment 3 to Segment 4 (median 31.3%,
range 29.8%--33.2%; Spearman rank correlation $\rho=0.92$ between Segment 3 and
Segment 4 detector rates). The array-mean row averages the 18 detector means
and reports the fractional reduction between the Segment 3 and Segment 4 array
means.

\clearpage

## Appendix B. Spectral-Modulation Basis Definitions

The 15 dimensionless basis functions $B_j(\lambda)$ in Section 5.2 (Eq. 15) are
defined directly in wavelength $\lambda$ (in nanometers) across each detector's
nonzero effective-area support $[\lambda_{\min,D},\lambda_{\max,D}]$. Define
eight ordered wavelength knots consisting of the blue and red support edges and
the six LED centers (Section 2.1):

$$
\kappa_0=\lambda_{\min,D},\qquad
\kappa_i=\lambda_{\mathrm{LED},i}\ (i=1,\ldots,6),\qquad
\kappa_7=\lambda_{\max,D}.
$$

Seven gap modes span the intervals between adjacent knots, vanishing at both
knots and peaking at unity at each interval midpoint:

$$
G_\ell(\lambda)=
\begin{cases}
\sin^2\!\left(\pi\dfrac{\lambda-\kappa_{\ell-1}}
{\kappa_\ell-\kappa_{\ell-1}}\right),
&\kappa_{\ell-1}\le\lambda\le\kappa_\ell,\\
0,&\text{otherwise},
\end{cases}
\qquad \ell=1,\ldots,7.
$$

Six raised-cosine nodal modes are centered on LED1--LED6, rising from zero at
the preceding knot to unity at the LED center and falling back to zero at the
next knot:

$$
H_i(\lambda)=
\begin{cases}
\dfrac{1}{2}\left[1-\cos\!\left(\pi\dfrac{\lambda-\kappa_{i-1}}
{\kappa_i-\kappa_{i-1}}\right)\right],
&\kappa_{i-1}\le\lambda<\kappa_i,\\
\dfrac{1}{2}\left[1+\cos\!\left(\pi\dfrac{\lambda-\kappa_i}
{\kappa_{i+1}-\kappa_i}\right)\right],
&\kappa_i\le\lambda\le\kappa_{i+1},\\
0,&\text{otherwise},
\end{cases}
\qquad i=1,\ldots,6.
$$

The two raised-cosine endpoint modes take value unity at their detector-specific
support edge, taper to zero at the nearest LED, and remain at unity outside the
support:

$$
\begin{aligned}
H_0(\lambda)&=
\begin{cases}
1,&\lambda\le\kappa_0,\\
\dfrac{1}{2}\left[1+\cos\!\left(\pi\dfrac{\lambda-\kappa_0}
{\kappa_1-\kappa_0}\right)\right],&\kappa_0<\lambda<\kappa_1,\\
0,&\lambda\ge\kappa_1,
\end{cases}
\\[6pt]
H_7(\lambda)&=
\begin{cases}
0,&\lambda\le\kappa_6,\\
\dfrac{1}{2}\left[1-\cos\!\left(\pi\dfrac{\lambda-\kappa_6}
{\kappa_7-\kappa_6}\right)\right],&\kappa_6<\lambda<\kappa_7,\\
1,&\lambda\ge\kappa_7.
\end{cases}
\end{aligned}
$$

The 15 functions in Eq. (15) are ordered from Eqs. (30)--(32) as $B_j=G_j$ for
$j=1,\ldots,7$, $B_8=H_0$ (blue endpoint), $B_9=H_7$ (red endpoint), and
$B_{9+i}=H_i$ for LED $i=1,\ldots,6$. All modes are continuously differentiable
with zero slope at every knot.
