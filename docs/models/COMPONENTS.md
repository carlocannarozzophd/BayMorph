# Morphological Components

BayMorph builds its ten morphology models from nine components. The four
models that accept a single image or several are sums of three of them: the
Sérsic profile, the exponential disc and the unresolved point source. The
six models for a single image add six components of their own, described at
the end of this page: the generalized Sérsic profile, the core-Sérsic
profile, the broken exponential disc, the Ferrers bar, the Gaussian ring and
the exponential disc with spiral arms. A component describes intrinsic light only; it owns no PSF, no
noise and no prior.

## Sérsic profile

**Definition.** About its centre $(x_0, y_0)$, the elliptical radius is

$$
R^2 = x'^2 + \left(\frac{y'}{q}\right)^2,
\qquad
\begin{aligned}
x' &= (x - x_0)\cos\theta + (y - y_0)\sin\theta,\\
y' &= -(x - x_0)\sin\theta + (y - y_0)\cos\theta,
\end{aligned}
$$

and the surface brightness follows the law of Sérsic
([1963][sersic1963], [1968][sersic1968]),

$$
I(R) = I_e \exp\left\{-b_n\left[\left(\frac{R}{R_e}\right)^{1/n} - 1\right]\right\}.
$$

$b_n$ makes $R_e$ the half-light radius: it solves
$\gamma(2n, b_n) = \Gamma(2n)/2$ ([Ciotti 1991][ciotti1991];
[Graham & Driver 2005][graham-driver2005]) and is computed exactly as the
inverse of the regularized incomplete gamma function, not from an
approximation. It is
0.693 for $n = 0.5$, 1.678 for $n = 1$, 3.672 for $n = 2$ and 7.669 for
$n = 4$.

![Diagram of an elliptical isophote on the pixel grid: centre (x0, y0), half-light radius along the major axis, minor semi-axis q times Re, and the position angle theta measured from +x towards +y](figures/geometry-light.png#gh-light-mode-only)
![Diagram of an elliptical isophote on the pixel grid: centre (x0, y0), half-light radius along the major axis, minor semi-axis q times Re, and the position angle theta measured from +x towards +y](figures/geometry-dark.png#gh-dark-mode-only)

*The conventions of every component: pixel [j, i] is centred at (x, y) = (i, j); Rₑ lies along the major axis, the minor semi-axis is q Rₑ, and θ runs from +x towards +y, with +y up as BayMorph displays images.*

![Two plots: surface brightness relative to its value at Re against R/Re for n from 0.5 to 6, and the fraction of light enclosed within R](figures/sersic_profiles-light.png#gh-light-mode-only)
![Two plots: surface brightness relative to its value at Re against R/Re for n from 0.5 to 6, and the fraction of light enclosed within R](figures/sersic_profiles-dark.png#gh-dark-mode-only)

*Left: the profile for indices from 0.5 to 6; a higher index means a steeper core and more extended wings. Right: the light enclosed within R, which is one half at R = Rₑ for every index.*

**Normalization.** The amplitude follows from the total flux of the
continuous profile over the full plane, that of
[Graham & Driver (2005)][graham-driver2005] with the factor $q$ of
elliptical isophotes,

$$
F = 2\pi q I_e R_e^2\, n\, e^{b_n} b_n^{-2n}\, \Gamma(2n),
$$

so `flux` is a property of the galaxy, independent of the cutout, the pixel
scale, the PSF and the backend.

**Parameters.**

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `flux` | total flux of the continuous profile | image units | $F > 0$ |
| `re` | half-light radius along the major axis | pixels | $R_e > 0$ |
| `n` | Sérsic index | | $n > 0$ |
| `q` | axis ratio $b/a$ | | $0 < q \le 1$ |
| `theta` | position angle of the major axis, from $+x$ towards $+y$ | radians | finite, period π |
| `x0`, `y0` | centre | pixels of the cutout | finite |

The position angle is periodic: $\theta$ and $\theta + \pi$ describe the
same profile. Every model declares that period for each of its position
angles. In the fit of one image, when the prior of an angle is uniform over
exactly one period, as is the default from −π/2 to π/2, a posterior near
±π/2 lies on both ends of the range, so its summary is taken on the branch
of the posterior, with the median in the range of the prior (see
[Results](../guide/RESULTS.md#parameter-estimates)). The truth of a simulated image records `theta` reduced onto
[−π/2, π/2).

**Rendering.** Detector pixels are finite regions, so the expected value of
a pixel is an integral of the profile, and the PSF decides which integral:

- with a PSF that does not include the pixel response, which only the
  Python API can give, the profile is integrated over each pixel before
  convolution. The integrator, `hybrid`, uses Gauss-Legendre quadrature away
  from the centre and semi-analytic pixel integrals about the cusp, ring by
  ring until two rings of pixels in a row change by less than 1e-4 of the
  total flux. Against the semi-analytic integral of every pixel, over 300
  profiles with `n` from 0.5 to 6, `re` from 0.5 to 8 px and `q` from 0.25 to
  1, the largest error of a pixel was 4.7e-5 of the total flux, for a compact
  and flat profile (`n` = 1, `re` = 2 px, `q` = 0.25); with `re` of at least
  1 px it was 1.6e-6 for `q` of at least 0.5 and 4e-8 for round profiles.
  When the centre lies off the line of a pixel edge but within 1e-3 px of it,
  the angular integrand of the semi-analytic integral has a narrow layer,
  which the integral resolves by splitting its angular intervals at points
  graded toward their ends;
- with an empirical or a Gaussian PSF, which contain the pixel response,
  the profile follows the effective-PSF rendering: within a smooth
  window about the centre it is integrated over cells eleven times finer and
  convolved with the sub-pixel kernels of the PSF, and outside it it is
  sampled at pixel centres and convolved with the native kernel. See
  [Point-Spread Functions](PSF.md).

**Python.** `baymorph.SersicModel(flux, re, n, q, theta, x0, y0)`; its
`render(shape)` integrates the profile over the pixels of a grid.

## Exponential disc

**Definition.** The exponential disc of [Freeman (1970)][freeman1970], the
Sérsic profile with $n = 1$ fixed:

$$
I(R) = I_e \exp\left[-b_1\left(\frac{R}{R_e} - 1\right)\right],
\qquad b_1 = 1.678.
$$

Its `re` is the half-light radius, not the exponential scale length $h$:
$h = R_e / b_1 \approx 0.596\, R_e$. Its parameters are those of the Sérsic
profile without `n`.

**Python.** `baymorph.models.ExponentialComponent(flux, re, q, theta, x0, y0)`,
whose arguments are keyword-only.

## Point source

**Definition.** An unresolved source is a Dirac distribution,

$$
I(\mathbf{x}) = F\,\delta(\mathbf{x} - \mathbf{x}_0),
$$

so its expected image is the PSF itself, scaled by the flux and placed at
the source position, as the PSF component of GALFIT
([Peng et al. 2010][peng2010]) models an unresolved source. It is never
approximated by a narrow Sérsic or Gaussian profile, and it is never
convolved twice.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `flux` | total flux before the PSF | image units | $F > 0$ |
| `x0`, `y0` | position | pixels of the cutout | finite |

**Rendering.** With an empirical PSF the source is placed by interpolating
between the sub-pixel kernels of the PSF. With a Gaussian PSF it is the
Gaussian centred at the source position and integrated over each pixel of
a 25 x 25 px kernel, normalized to unit sum: the effective PSF at the exact
position, with which the extended components are rendered, so a point
source and a very compact component are drawn alike. Any other optical PSF
without sub-pixel kernels, which only the Python API can give, has its
normalized kernel shifted by cubic-spline interpolation; the negative ringing this
introduces is clipped only while it stays below 1 percent of the flux, and
an error is raised beyond. A PSF that contains the pixel response but has
no sub-pixel kernels cannot place a point source. Flux that falls outside
the image is lost, not redistributed.

![Three small images of the same point source rendered through a Gaussian PSF, with its centre 0, 0.25 and 0.5 pixel from a pixel centre, and the central row of each](figures/point_source_placement-light.png#gh-light-mode-only)
![Three small images of the same point source rendered through a Gaussian PSF, with its centre 0, 0.25 and 0.5 pixel from a pixel centre, and the central row of each](figures/point_source_placement-dark.png#gh-dark-mode-only)

*A point source through a Gaussian PSF of 2.5 px FWHM, offset from a pixel centre by 0, 0.25 and 0.5 px: the light is shared among pixels according to the true position, marked by the dot. The last panel shows the row y = 5 of each image.*

**Python.** `baymorph.models.PointSourceModel(flux, x0, y0)`; it has no
`render()` method, because it needs a PSF to be rendered.

## Components of the other models

The components of `boxy_sersic`, `core_sersic`, `bulge_broken_disk`,
`bulge_disk_bar`, `bulge_disk_ring` and `bulge_disk_spiral` are rendered by
the same rules as the Sérsic profile, so every PSF renders them as it
renders the Sérsic profile:

- under a PSF without the pixel response, Gauss-Legendre quadrature over
  the pixels;
- under an empirical or a Gaussian PSF, the effective-PSF rendering;
- in both cases, adaptive integration about the centre and on the cells a
  component declares non-smooth;
- for a component whose light ends at an edge, cells the edge crosses split
  until they are small, since the test of agreement of adaptive integration
  cannot see a sliver of light that no node samples;
- for an oscillating component, adaptive integration of the cells where its
  wavelength is shorter than the rule in use resolves: five cells for the
  pixels under a PSF without the pixel response, forty for the finer cells
  of the effective-PSF rendering.

Their `flux` is the total flux over the whole plane, as for the Sérsic
profile. Each is validated within a rendering domain, which the page of
each model states and the configuration enforces.

### Generalized Sérsic profile

**Definition.** The Sérsic profile of the generalized radius

$$
m = \left(|x'|^{c} + \left|\frac{y'}{q}\right|^{c}\right)^{1/c},
\qquad c = 2 + c_0,
$$

with $c_0 > 0$ for boxy and $c_0 < 0$ for discy isophotes; $c_0 = 0$ gives
the Sérsic profile. These are the generalized ellipses of
[Athanassoula et al. (1990)][athanassoula1990], in the parametrization of
GALFIT ([Peng et al. 2010][peng2010]) and Imfit ([Erwin 2015][erwin2015]).
The area within $m$ is $K(c)\,q\,m^2$, with
$K(c) = 4\,\Gamma(1 + 1/c)^2/\Gamma(1 + 2/c)$, which is $\pi$ over the
area ratio $R(c)$ of [Peng et al. (2002)][peng2002], so $R_e$ remains the
semi-major radius of the half-light isophote and the flux normalization is
analytic. Where $c$ is not an even integer, the radius is not smooth on the
axes of the isophotes, and those cells are integrated adaptively. At
$c_0 = -1$ it has a kink there, and the rendering is accurate to about
1e-6 of the flux instead of 1e-8.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `c0` | isophote shape | | $c_0 \ge -1$, convex isophotes |

and the parameters of the Sérsic profile.

**Python.** `baymorph.models.GeneralizedSersicComponent(flux, re, n, q, c0,
theta, x0, y0)`.

### Core-Sérsic profile

**Definition.** On ellipses of elliptical radius $R$,

$$
I(R) = I' \left[1 + \left(\frac{R_b}{R}\right)^{\alpha}\right]^{\gamma/\alpha}
\exp\left\{-b_n \left[\frac{R^{\alpha} + R_b^{\alpha}}{R_e^{\alpha}}
\right]^{1/(\alpha n)}\right\}
$$

([Graham et al. 2003][graham2003]; [Trujillo et al. 2004][trujillo2004]): a
power law of slope $\gamma$ within the break radius $R_b$, the Sérsic
profile beyond it, and a
transition that sharpens with $\alpha$. $I'$ follows from `flux` by a
radial integral computed numerically in $\ln R$, with the power law added
analytically below $10^{-10} R_b$; it agrees with an independent integral
within 1e-9. The power-law cusp is integrated adaptively; it converges for
the validated slopes, and a slope near 2, where the central flux diverges,
raises an error instead. A break radius far larger than $R_e$, with small
$n$ and $\alpha$, gathers the light into a spike far narrower than a pixel,
which the nodes of adaptive integration can miss: the cells about the
centre are then split down to the scale of the spike, and a steep cusp that
does not converge within it raises an error rather than lose the light.
Such a spike lies outside the validated domain: the core scale
$R_s = R_b [(1 + 1/K)^{\alpha n} - 1]^{1/\alpha}$, with
$K = b_n (R_b/R_e)^{1/n}$, the radius at which the outer factor of the
profile falls by a factor $e$ and about which the light of such a core lies,
must stay at least 0.02 px over the whole prior, which the configuration
checks on a grid of the prior box of $R_e$, $n$, $R_b$ and $\alpha$.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `rb` | break radius | pixels | $R_b > 0$ |
| `gamma` | inner slope | | $\gamma < 2$ |
| `alpha` | sharpness of the transition | | $\alpha > 0$ |

and the parameters of the Sérsic profile.

**Python.** `baymorph.models.CoreSersicComponent(flux, re, n, rb, gamma,
alpha, q, theta, x0, y0)`.

### Broken exponential disc

**Definition.** On ellipses of elliptical radius $r$, the disc of
[Erwin, Pohlen & Beckman (2008)][erwin2008],

$$
I(r) = I_0 \exp\left(-\frac{r}{h_{\mathrm{in}}}\right)
\left[\frac{1 + e^{(r - r_b)/w_b}}{1 + e^{-r_b/w_b}}\right]^{
w_b (1/h_{\mathrm{in}} - 1/h_{\mathrm{out}})},
$$

with the width $w_b$ of the break in place of their sharpness
$\alpha = 1/w_b$, so that every parameter but the flux is a length. $I_0$
follows from `flux` by a radial integral computed numerically and split at
the break. With $h_{\mathrm{out}} = h_{\mathrm{in}}$ it is the exponential
disc, which it reproduces within 2.3e-7 of the peak.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `h_in`, `h_out` | scale lengths inside and outside the break | pixels | positive |
| `rb` | break radius | pixels | positive |
| `wb` | width of the break | pixels | positive |

and the flux, axis ratio, position angle and centre of the Sérsic profile.

**Python.** `baymorph.models.BrokenExponentialComponent(flux, h_in, h_out,
rb, wb, q, theta, x0, y0)`.

### Ferrers bar

**Definition.** On generalized ellipses of radius $m$ and shape $c_0$, the
Ferrers profile, named after the ellipsoids of
[Ferrers (1877)][ferrers1877], in the form of GALFIT
([Peng et al. 2010][peng2010]) with its central slope fixed to zero,

$$
I(m) = I_0 \left[1 - \left(\frac{m}{a}\right)^{2}\right]^{\alpha}
\quad (m < a), \qquad I(m) = 0 \quad (m \ge a).
$$

The light ends at the semi-major length $a$; the slope at the edge is
infinite for $\alpha < 1$, finite for $\alpha = 1$ and zero beyond. Boxy
isophotes, $c_0 > 0$, describe bars
([Athanassoula et al. 1990][athanassoula1990]). The flux is analytic,

$$
F = \frac{K(c)\, q\, I_0\, a^{2}}{\alpha + 1}.
$$

The cells within two cells of the edge, and the axes inside the bar for
isophotes that are not smooth there, are integrated adaptively; the cells
the edge crosses are split until their side is $a/512$. A bar inside the
image then holds its analytic flux within 1e-7.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `a` | semi-major length, where the light ends | pixels | $a > 0$ |
| `alpha` | sharpness of the edge | | $\alpha > 0$ |
| `c0` | isophote shape | | $c_0 \ge -1$, convex isophotes |

and the flux, axis ratio, position angle and centre of the Sérsic profile.

**Python.** `baymorph.models.FerrersBarComponent(flux, a, alpha, c0, q,
theta, x0, y0)`.

### Gaussian ring

**Definition.** On ellipses of elliptical radius $m$, the ring of Imfit
([Erwin 2015][erwin2015]),

$$
I(m) = A \exp\left[-\frac{(m - r)^{2}}{2\sigma^{2}}\right],
$$

whose crest lies at the semi-major radius $r$ and whose width along the
major axis is $\sigma$. The flux is analytic,

$$
F = 2\pi q A \left\{\sigma^{2} e^{-r^{2}/(2\sigma^{2})}
+ \sqrt{\frac{\pi}{2}}\, r\sigma
\left[1 + \operatorname{erf}\left(\frac{r}{\sqrt{2}\,\sigma}\right)
\right]\right\},
$$

the circumference times the area of the Gaussian, $2\pi r q$ times
$\sqrt{2\pi}\,\sigma A$, for a ring much wider than its width. On the minor
axis the ring is $q\sigma$ wide; a ring narrower than one cell there is
integrated adaptively within $7\sigma$ of its crest.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `r` | semi-major radius of the crest | pixels | $r > 0$ |
| `sigma` | width along the major axis | pixels | $\sigma > 0$ |

and the flux, axis ratio, position angle and centre of the Sérsic profile.

**Python.** `baymorph.models.GaussianRingComponent(flux, r, sigma, q, theta,
x0, y0)`.

### Exponential disc with spiral arms

**Definition.** The exponential disc $I_d$ modulated by two logarithmic
arms,

$$
I(R, \varphi) = I_d(R) \left\{1 + A(R) \cos\left[2(\varphi - \varphi_0)
- 2 w \ln\left(\frac{R}{R_e}\right)\right]\right\},
\qquad
A(R) = A_0 \left[1 - e^{-(R/r_{\mathrm{in}})^{2}}\right],
$$

where $R$ and $\varphi$ are the radius and the azimuth in the plane of the
disc, $w = \cot\psi$ for the pitch angle $\psi$, and $\varphi_0$ the
azimuth of an arm at $R_e$. The cosine integrates to zero over every
ellipse, so the flux is that of the disc, exactly. The disc is rendered by
the production rules of the Sérsic profile, and only the zero-mean
modulation by the generic rules. Its wavelength on the detector is at least
$\pi q R / \sqrt{1 + w^2}$, so it falls below a cell near the centre; the
cells where it is shorter than the rule resolves are integrated adaptively.
For $w > 0$ the arms draw a Z on the detector, with $x$ to the right and $y$
up, and for $w < 0$ an S.

The modulation is the logarithmic-spiral mode with two arms that the
two-dimensional Fourier analyses of
[Puerari & Dottori (1992)][puerari-dottori1992] and
[Davis et al. (2012)][davis2012] measure on images of spiral galaxies.
GALFIT ([Peng et al. 2010][peng2010]) draws logarithmic arms differently,
by rotating the coordinates of a component. The fading of the arms toward
the centre, $A(R)$, is a choice of BayMorph.

| Parameter | Meaning | Units | Domain |
| --- | --- | --- | --- |
| `amplitude` | relative amplitude $A_0$ | | $0 \le A_0 \le 1$ |
| `winding` | $w = \cot\psi$ | | finite |
| `phase` | azimuth of an arm at $R_e$ | radians | finite, period $\pi$ |
| `r_in` | radius over which the arms fade toward the centre | pixels | $r_{\mathrm{in}} > 0$ |

and the flux, half-light radius, axis ratio, position angle and centre of
the exponential disc.

**Python.** `baymorph.models.LogSpiralDiskComponent(flux, re, q, theta,
amplitude, winding, phase, r_in, x0, y0)`.

## References

- [Athanassoula E. et al., 1990, MNRAS, 245, 130][athanassoula1990]: generalized ellipses and the boxy isophotes of bars.
- [Ciotti L., 1991, A&A, 249, 99][ciotti1991]: the equation that defines $b_n$.
- [Davis B. L. et al., 2012, ApJS, 199, 33][davis2012]: logarithmic-spiral modes and the pitch angle.
- [Erwin P., 2015, ApJ, 799, 226][erwin2015]: the parametrization $c = 2 + c_0$ and the Gaussian ring.
- [Erwin P., Pohlen M., Beckman J. E., 2008, AJ, 135, 20][erwin2008]: the broken exponential disc.
- [Ferrers N. M., 1877, Q. J. Pure Appl. Math., 14, 1][ferrers1877]: the ellipsoids after which the Ferrers profile is named.
- [Freeman K. C., 1970, ApJ, 160, 811][freeman1970]: the exponential disc.
- [Graham A. W., Driver S. P., 2005, PASA, 22, 118][graham-driver2005]: $b_n$ and the total flux of the Sérsic profile.
- [Graham A. W. et al., 2003, AJ, 125, 2951][graham2003]: the core-Sérsic profile.
- [Peng C. Y. et al., 2002, AJ, 124, 266][peng2002]: the area of generalized ellipses.
- [Peng C. Y. et al., 2010, AJ, 139, 2097][peng2010]: the parametrization $c = 2 + c_0$, the Ferrers profile of bars and the PSF component of unresolved sources.
- [Puerari I., Dottori H. A., 1992, A&AS, 93, 469][puerari-dottori1992]: logarithmic-spiral modes of spiral galaxies.
- [Sérsic J. L., 1963, Boletín de la Asociación Argentina de Astronomía, 6, 41][sersic1963]: the Sérsic profile.
- [Sérsic J. L., 1968, Atlas de Galaxias Australes, Observatorio Astronómico, Córdoba][sersic1968]: the Sérsic profile.
- [Trujillo I. et al., 2004, AJ, 127, 1917][trujillo2004]: the core-Sérsic profile.

[athanassoula1990]: https://ui.adsabs.harvard.edu/abs/1990MNRAS.245..130A/abstract
[ciotti1991]: https://ui.adsabs.harvard.edu/abs/1991A%26A...249...99C/abstract
[davis2012]: https://ui.adsabs.harvard.edu/abs/2012ApJS..199...33D/abstract
[erwin2015]: https://ui.adsabs.harvard.edu/abs/2015ApJ...799..226E/abstract
[erwin2008]: https://ui.adsabs.harvard.edu/abs/2008AJ....135...20E/abstract
[ferrers1877]: https://ui.adsabs.harvard.edu/abs/1877QJPAM..14....1F/abstract
[freeman1970]: https://ui.adsabs.harvard.edu/abs/1970ApJ...160..811F/abstract
[graham-driver2005]: https://ui.adsabs.harvard.edu/abs/2005PASA...22..118G/abstract
[graham2003]: https://ui.adsabs.harvard.edu/abs/2003AJ....125.2951G/abstract
[peng2002]: https://ui.adsabs.harvard.edu/abs/2002AJ....124..266P/abstract
[peng2010]: https://ui.adsabs.harvard.edu/abs/2010AJ....139.2097P/abstract
[puerari-dottori1992]: https://ui.adsabs.harvard.edu/abs/1992A%26AS...93..469P/abstract
[sersic1963]: https://ui.adsabs.harvard.edu/abs/1963BAAA....6...41S/abstract
[sersic1968]: https://ui.adsabs.harvard.edu/abs/1968adga.book.....S/abstract
[trujillo2004]: https://ui.adsabs.harvard.edu/abs/2004AJ....127.1917T/abstract
