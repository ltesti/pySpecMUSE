Flux correction and FITS output
===============================

Each :py:class:`~pySpecMUSE.CubeMUSE.CubeMUSE` carries a multiplicative flux
correction, ``field.flux_correction``, defined on the ``field.wl`` grid. It is
1 at all wavelengths (no correction) until
:py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.compute_flux_correction` is run.
:py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.write_spectra_fits` applies it by
default, so it also works before a correction has been computed, and can
write the spectra without it on request.

Compute the correction from broad-band photometry
-------------------------------------------------

The extracted spectra (aperture corrected by default) are integrated through
the filter curves of one or more photometric catalogues. They are converted to
Vega magnitudes with ``m = -2.5 log10(F) - zp`` (see `Magnitude systems and zero
points`_) and compared with the catalogue magnitudes of the stars matched within
``max_sep_arcsec``. Only stars that pass the checks described in `Selection of
the calibration stars`_ are used: not saturated, spectra with enough
signal-to-noise ratio, valid magnitudes within ``mag_range``, not clipped as
outliers. The median offset in each band, ``dmag = m_synthetic - m_catalogue``,
is placed at the effective wavelength of the filter and fitted with a polynomial
in wavelength, each band weighted by the inverse of the dispersion of its points.
The correction is ``10**(0.4 * dmag(lambda))``. Matching uses ``star.skycoo``, so
the :doc:`astrometry` must be corrected first. Without it the method stops with an
error and computes nothing. ``force_without_astrometry=True`` computes the
correction anyway, matching with the original coordinates. In that case a warning
is printed in red in the terminal and at the top of both diagnostic figures. The
result records ``astrometry_corrected = False``, and the spectrum headers record
``FCASTCOR = F``.

.. code-block:: python

   from pySpecMUSE import wfi_bands

   # WFI catalogue of Trumpler 14: columns RA, Dec, v, ev, r, er, i, ei
   result = field.compute_flux_correction(
       "Trumpler14.VEGA", wfi_bands(("V", "R", "I")),
       max_sep_arcsec=0.5, fit_order=1,
   )
   print(result["bands"])

Calibrate against the WFI catalogue of Trumpler 14
--------------------------------------------------

:py:func:`~pySpecMUSE.fluxcal.wfi_bands` defines the V/89 (ESO#843), Rc/162
(ESO#844) and I/203 (ESO#879) bands of the ESO/MPG 2.2 m Wide Field Imager. Their
curves are included in pySpecMUSE, from the
`SVO Filter Profile Service <http://svo2.cab.inta-csic.es/theory/fps/>`_. All three
lie within the MUSE range. ``response="full"`` (the default) uses the full
response (filter × optics × CCD), the one to use for synthetic photometry;
``response="filter"`` uses the filter transmission alone. The magnitudes are Vega
magnitudes, with zero points computed from the WFI curves (see `Magnitude systems
and zero points`_). The WFI V zero point differs from the MUSE V one by 0.07 mag,
so do not use ``MUSE_VEGA_ZP`` with the WFI curves.

The default columns are those of the catalogue ``Trumpler14.VEGA``: ``RA`` and
``Dec`` in degrees, magnitudes ``v``, ``r``, ``i`` and errors ``ev``, ``er``,
``ei``. ``columns``, ``err_columns`` and ``prefix`` (e.g. ``"WFI_"``, to
combine it with another catalogue that has bands of the same names) adapt it to
other WFI catalogues.

The catalogue is a whitespace-separated table, with the column names in a header
line that starts with ``#``. 99.9999 marks a missing magnitude, and is ignored
through ``invalid_mag`` (default 99).
:py:func:`~pySpecMUSE.fluxcal.read_photometric_catalog` reads it, and is used
whenever a file name is given as the catalogue:

.. code-block:: python

   from pySpecMUSE import read_photometric_catalog, wfi_bands

   wfi = read_photometric_catalog("Trumpler14.VEGA")
   result = field.compute_flux_correction(wfi, wfi_bands(), max_sep_arcsec=0.5)

Any band can be used
--------------------

A band is defined by its transmission curve and the catalogue column holding its
magnitudes. Its magnitudes are Vega magnitudes unless an explicit zero point or
the AB system is given. Use :py:func:`~pySpecMUSE.fluxcal.make_band`, or a
dictionary with the same keys.

.. code-block:: python

   from pySpecMUSE import make_band

   # curve in a file (nm, percent), Vega magnitudes (the default),
   # magnitude errors in the column "ev" of the catalogue
   v_band = make_band("V", "my_V_filter.dat", "v", wl_scale=10, err_column="ev")
   # catalogue magnitudes in the AB system
   my_band = make_band("z", "my_z_filter.dat", "zmag", system="AB",
                       wl_scale=10, thr_scale=0.01)
   # curve as arrays (Angstrom, fraction), explicit zero point
   my_ha = make_band("Ha", (wl_ha, thr_ha), "ha_mag", zp=21.95)

Each band offset is placed at ``lambda_eff``, the pivot wavelength of the part of
the filter that lies within the spectral range.

``err_column`` names the catalogue column with the magnitude errors
(``err_kind="snr"`` if it holds the flux signal-to-noise ratio instead). The
Gaia bands use ``phot_*_mean_flux_over_error``, so the Gaia file must contain
these columns. They are included when the query is made with
``gaia_columns="*"`` and in the default columns of a new query.

Magnitude systems and zero points
---------------------------------

Synthetic magnitudes are ``m = -2.5 log10(F) - zp + mag_offset``, where ``F`` is
the mean flux density through the filter in erg s\ :sup:`-1` cm\ :sup:`-2`
Å\ :sup:`-1`, weighted as the spectra (``weighting``). By default all magnitudes
are Vega magnitudes, for every band and every catalogue:

* bands defined with :py:func:`~pySpecMUSE.fluxcal.make_band` or a dictionary
  (``system="Vega"``, the default). The zero point is computed from the filter
  curve of the band (:py:func:`~pySpecMUSE.fluxcal.vega_zero_point`): the
  spectrum of Vega is integrated through the filter with the same weighting, and
  Vega has magnitude 0 in every band. The spectrum is the HST CALSPEC
  ``alpha_lyr_stis_012`` (Bohlin et al. 2020, AJ 160, 21), included in
  pySpecMUSE. ``vega_mag`` sets another magnitude for Vega (e.g. 0.03).
* the Gaia bands (:py:func:`~pySpecMUSE.fluxcal.gaia_bands`, ``system="VEGAMAG"``,
  the default). They use the Vega zero points of the Gaia archive (see
  `Calibrate against Gaia`_), so that the synthetic magnitudes follow the same
  definition as the catalogue. These differ from the CALSPEC zero points of the
  same passbands by 0.007 (BP) to 0.024 mag (RP), because Gaia adopts another
  model of Vega and Vega = 0.023 mag.

Other systems must be asked for: ``system="AB"`` computes the AB zero point from
the filter curve (:py:func:`~pySpecMUSE.fluxcal.ab_zero_point`), and ``zp=``
gives an explicit zero point. An explicit zero point must belong to the filter
curve of the band. ``MUSE_VEGA_ZP`` holds the Vega zero points of the MUSE
pipeline filters (Johnson-Cousins B, V, R, I). Using them with the curves of
another instrument (e.g. WFI) introduces errors of a few hundredths of a mag. With
the Vega = 0 convention the Bessell B, V, R, I curves reproduce ``MUSE_VEGA_ZP``
within 0.01-0.03 mag; the remaining difference comes from the filter curves.
``mag_offset`` shifts a band, for example for a catalogue with a known offset
from the standard system.

The ``system`` column of the ``bands`` table and the ``FCSYSi`` keywords of the
spectrum headers record the system of each band: ``Vega``, ``Vega (Gaia)``,
``AB``, or ``zp`` for an explicit zero point.

Errors of the points
--------------------

Each star gives one point per band, ``dmag = m_synthetic - m_catalogue``. Its
error, ``dmag_err_<band>`` in ``result["stars"]``, is the quadratic sum of two
terms:

* the catalogue error, ``mag_ref_err_<band>``;
* the error of the synthetic magnitude, ``mag_syn_err_<band>``. It is
  propagated from the ``rms_spectrum`` of each star, scaled by the aperture
  correction like the spectrum, through the filter weights:
  σ\ :sub:`F`\ :sup:`2` = Σ (w\ :sub:`i` σ\ :sub:`i`)\ :sup:`2` / (Σ w\ :sub:`i`)\ :sup:`2`,
  σ\ :sub:`m` = 1.0857 σ\ :sub:`F` / F.

A missing term counts as zero: without an ``err_column``, or with
``use_noise=False``, the point carries only the other term. The pixels are
treated as independent. Adjacent pixels of the cube are correlated, and the
running rms also contains real spectral structure, so the synthetic error is only
an estimate.

The ``bands`` table gives, for the stars used, ``median_err``, the median error
of the points, and ``chi2_red``, the reduced χ\ :sup:`2` of the points about the
band offset. A ``chi2_red`` well above 1 means that the scatter is not explained
by the errors: colour terms, blends or calibration problems. By default the band
offset is the median of the points (``offset_method="median"``).
``offset_method="weighted"`` uses the mean weighted by 1/``dmag_err``\ :sup:`2`
instead. Only use it when ``chi2_red`` is close to 1, otherwise the brightest
stars dominate.

With either method the error of the band offset, ``offset_err`` (and the
``FCERRi`` header keywords), is the dispersion of the points used: their sample
standard deviation, also in the ``scatter`` column. It is not the formal error of
the mean, which is smaller by about √N and is given for reference in
``offset_err_mean``. The fit across wavelength uses the same dispersions as
weights.

Calibrate against Gaia
----------------------

pySpecMUSE includes the Gaia (E)DR3 G, G\ :sub:`BP` and G\ :sub:`RP`
passbands and zero points (Riello et al. 2021, A&A 649, A3), taken from the
`ESA Gaia passbands page <https://www.cosmos.esa.int/web/gaia/edr3-passbands>`_.
They also apply to DR3. Synthetic magnitudes are computed in the AB system from
the passbands and shifted by ZP\ :sub:`VEGAMAG` − ZP\ :sub:`AB` to the Vega
system of the Gaia archive (the default, ``system="VEGAMAG"``). This reproduces the absolute definition of the Gaia
magnitudes to about 1 mmag.

.. code-block:: python

   from pySpecMUSE import gaia_bands

   # query the Gaia archive around the stars, and use G, BP and RP
   result = field.compute_flux_correction("gaia")

   # or read the Gaia file written by correct_astrometry(..., write_gaia=True),
   # Gaia_DR3_f<field>.fits in datadir (gaia_dir=... for another directory)
   result = field.compute_flux_correction("gaia", read_gaia=True, mag_range=(None, 16.5))

   # or reuse the Gaia table of the astrometric correction, with chosen bands
   astro = field.correct_astrometry(reference="gaia")
   result = field.compute_flux_correction(
       astro["ref_table"], gaia_bands(("G", "RP")), ra_col="ra", dec_col="dec")

.. warning::

   MUSE covers 4750-9350 Å. That is only about 87% of the photon-weighted G
   response, 72% of BP and 92% of RP. The synthetic magnitudes miss the flux
   outside this range while the Gaia magnitudes include it, so the band offsets
   depend on the stellar colour. In tests with power-law spectra from
   f\ :sub:`λ` ∝ λ\ :sup:`-3.5` to λ\ :sup:`0.5`, the synthetic BP magnitude was
   biased by +0.44 to −0.04 mag, G by +0.31 to −0.02 mag and RP by −0.05 to +0.01
   mag. The correction derived from all three bands was then wrong by up to 0.2
   mag. Prefer RP, used alone as a grey correction or together with ground-based
   bands that MUSE covers fully. Use G and BP only for stars whose colours limit
   the missing flux.

Combine several catalogues
--------------------------

To use magnitudes from several catalogues together, pass a list with one
dictionary per catalogue instead of a single table. Each dictionary gives the
catalogue (``"table"``: a table, a file name, or ``"gaia"``) and its bands,
and optionally a ``"name"`` and its own ``"ra_col"``, ``"dec_col"``,
``"max_sep_arcsec"``, ``"mag_range"`` and ``"invalid_mag"``.

.. code-block:: python

   from pySpecMUSE import gaia_bands, wfi_bands

   catalogs = [
       # Gaia, read from Gaia_DR3_f<field>.fits (columns ra, dec), bright stars only
       {"table": "gaia", "name": "Gaia DR3", "bands": gaia_bands(("G", "BP", "RP")),
        "mag_range": (None, 16.5)},
       # WFI photometry of Trumpler 14 (columns RA, Dec, v, ev, r, er, i, ei)
       {"table": "Trumpler14.VEGA", "name": "WFI", "bands": wfi_bands(("V", "R", "I")),
        "ra_col": "RA", "dec_col": "Dec"},
   ]
   result = field.compute_flux_correction(catalogs, read_gaia=True,
                                          max_sep_arcsec=0.5, fit_order=1)

Each catalogue is matched to the stars and clipped on its own, and
``common_stars`` (default True) applies within a catalogue. The saturation and
signal-to-noise checks apply to the stars themselves, so a star that fails them
is left out of all the catalogues. The offsets of all
the bands of all the catalogues are then fitted together as a function of
wavelength, weighted by the dispersions of their points. Band names must be unique across catalogues: rename
clashing bands, for example ``wfi_bands(prefix="WFI_")`` or ``make_band("WFI_R", ...)``
(G, BP, RP and V, R, I do not clash). For ``"gaia"`` the
bands default to G, BP and RP and the columns to ``ra`` and ``dec``. The
``catalog`` column of ``result["bands"]`` and the ``FCCATi`` header keywords
record the catalogue of each band.

The weights are statistical errors only. A zero-point difference between two
catalogues is not part of them and appears as a disagreement between the band
offsets in the diagnostic figure, where each catalogue has its own colour and
symbol. The common fit is then a compromise between the catalogues: check the
offsets of each catalogue, and calibrate against one catalogue only (a list with
one dictionary, or a single table) if they disagree by more than their
dispersions.

The method stores the factor in ``field.flux_correction``, the full record
(band offsets, per-star table, fit coefficients and parameters) in
``field.flux_correction_info``, and sets ``field.has_flux_correction``. The
stellar spectra themselves are not modified.
``field.reset_flux_correction()`` restores the identity.

Inspect the diagnostic figures in ``figdir`` before using the result:

``f_flux_correction.pdf``
   One panel per band: ``m_synthetic - m_catalogue`` of each star against its
   synthetic MUSE magnitude, with the error bars of the points. The stars used
   are coloured by catalogue, the clipped stars are open grey circles, and the
   stars excluded beforehand (saturated, low signal-to-noise ratio, or outside
   ``mag_range``) are grey crosses. Stars far from the others (e.g. broken
   spectra) are left off scale, and their number is written in the panel. Each panel also shows the band offset with its error and the fitted
   correction at the band wavelength. The bottom panel shows the band offsets at
   their effective wavelengths together with the fitted correction, with the
   multiplicative factor on the right-hand axis.
``f_flux_correction_images.pdf`` (``plotfile_images``)
   The V and I images side by side. The stars used by each catalogue are drawn as
   open circles, with a different colour and radius for each catalogue. The
   saturated stars are marked with cyan crosses and the stars with low
   signal-to-noise spectra with magenta plus signs.

The figures are also shown in a notebook with ``show=True``, and can be redrawn
from the stored result, without recomputing, with
:py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.plot_flux_correction`.

Selection of the calibration stars
----------------------------------

The stars that enter the band offsets pass these checks, in this order. The
others are still listed in ``result["stars"]`` and shown in the figures, and the
correction is applied to all the stars.

1. **Match.** The star is matched to a catalogue source within
   ``max_sep_arcsec`` (columns ``matched``, ``sep_arcsec``).
2. **Saturation.** Stars brighter than the daofind magnitude ``magsat``
   (default: the ``saturation_magnitude`` of the pointing, as in
   :py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.correct_astrometry`) are saturated in
   the cube (column ``saturated``; ``n_saturated`` in the result).
3. **Signal-to-noise ratio of the spectrum.** For each band, the pixels used for
   the synthetic magnitude (filter transmission > 0) are checked one by one: a
   pixel fails if spectrum / ``rms_spectrum`` <= ``min_sn_thres`` (default 1), or
   if its noise is unknown. If more than a fraction ``max_low_sn`` (default 0.1)
   of the pixels of any band fail, the star is discarded from the whole flux
   calibration, in all the bands of all the catalogues. The fractions are in the
   columns ``frac_low_sn_<band>``, the result in ``low_sn`` and ``n_low_sn``.
   The check needs the rms spectra, computed by
   :py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.extract_spectra` (or
   :py:meth:`~pySpecMUSE.CubeMUSE.CubeMUSE.compute_rms_spectra`), and
   ``use_noise=True``; otherwise it is skipped with a warning.
   ``min_sn_thres=None`` disables it. In crowded, reddened fields the blue bands
   (V, BP) fail first, because faint red stars have little flux there.
4. **Catalogue magnitude.** The magnitude must be valid (below ``invalid_mag``,
   default 99) and within ``mag_range``, given as ``(bright, faint)`` for all the
   bands or as a dictionary per band. Use it to exclude faint stars with
   unreliable photometry.
5. **Clipping.** Outliers (blends, broken spectra) are rejected in each band by
   iterative sigma clipping (``sigma``, default 3, in units of 1.4826 × the
   median absolute deviation; ``maxiters``, default 5). With ``clip_trend=True``
   (default), after the first pass the clipping is done about a linear trend of
   ``dmag`` with the catalogue magnitude rather than about the median.
6. **Common stars.** By default (``common_stars=True``) a star is used only if
   its magnitudes pass checks 4 and 5 in every band of the catalogue, so that all
   the bands of a catalogue use the same stars. The condition applies within
   each catalogue: with Gaia and WFI together, the Gaia bands share one set of
   stars and the WFI bands another. A band with fewer than ``min_stars`` stars
   (e.g. emptied by ``mag_range``) is left out of the condition, so it does not
   remove the stars of the other bands. The band with the fewest stars limits
   the others: with Gaia that is usually BP. ``common_stars=False`` lets each
   band use every star that passes its own checks, which gives more stars per
   band. ``mag_range`` then selects each band on its own magnitude, so for
   example RP < 16.5 also takes stars that are faint in G and BP: use per-band
   limits (``mag_range={"G": (None, 16.5), "BP": (None, 16.5), "RP": (None, 15.5)}``)
   to control which stars are used.
7. **Enough stars.** A band with fewer than ``min_stars`` (default 3) stars used
   is left out of the fit (``in_fit`` False in the ``bands`` table).

The columns ``used_<band>`` of ``result["stars"]`` flag the stars used in each
band, and ``n_matched`` and ``n_used`` in the ``bands`` table count them.

Other options
-------------

* With three bands, ``fit_order=1`` leaves one degree of freedom, and any
  per-band zero-point error appears as a slope. A single band gives a grey
  correction.
* ``extrapolate="constant"`` holds the correction fixed beyond the bluest and
  reddest effective wavelengths instead of extrapolating the polynomial.
* ``weighting="energy"`` reproduces the band average used by earlier scripts.
  The default ``"photon"`` suits photon-counting photometry.

A warning is issued if part of a filter falls outside the spectral range. For
example, the red end of a broad I filter lies beyond the MUSE coverage, which
makes synthetic and catalogue magnitudes differ in a colour-dependent way.

Write the spectra
-----------------

.. code-block:: python

   # all the stars, flux corrected (the default)
   catalog = field.write_spectra_fits(outdir="spectra/")

   # all the stars, without the flux correction
   field.write_spectra_fits(outdir="spectra_nofc/", apply_flux_correction=False)

   # one star, or a list, by star id, index in field.stars or StarMUSE object
   field.write_spectra_fits(outdir="spectra/", stars="f7_20")
   field.write_spectra_fits(outdir="spectra_nofc/", stars=[0, 5, "f7_20"],
                            apply_flux_correction=False)

   # star 0 with and without the flux correction, in the same directory
   field.write_spectra_fits(outdir="spectra/", stars=0,
                            filename_template="spectrum_{id}_fluxcorr.fits")
   field.write_spectra_fits(outdir="spectra/", stars=0, apply_flux_correction=False,
                            filename_template="spectrum_{id}_nofluxcorr.fits")

This writes one file per star (``spectrum_<star id>.fits`` by default; see
``filename_template``). The corrected and uncorrected spectra have the same
file names, so write them to different directories or change
``filename_template``. Each file has an empty primary HDU, with the star
coordinates, extraction radii and the flux-correction coefficients and band
offsets in its header, followed by 1-d extensions with a linear
air-wavelength WCS (``CTYPE1 = 'AWAV'``):

``SPECTRUM``
   Sky-subtracted stellar spectrum, aperture corrected and, unless
   ``apply_flux_correction=False``, multiplied by the flux correction.
``SPECTRUM_NOAPC``
   The same spectrum without the aperture correction, as extracted in the
   aperture, multiplied by the flux correction when it is applied. It is always
   written, and ``SPECTRUM = SPECTRUM_NOAPC × APCORR``.
``SKY_SPECTRUM``, ``SKY_NOISE``
   Total sky and sky noise in the aperture, scaled as ``SPECTRUM`` for the flux
   correction.
``RMS``
   Running rms of the spectrum, scaled as ``SPECTRUM`` (``RMS / APCORR`` is the
   rms without the aperture correction). Written if the rms spectra were
   computed.
``APCORR``, ``FLUXCORR``
   The dimensionless correction factors (``APCORR`` only for aperture-corrected
   spectra). ``FLUXCORR`` holds the computed flux correction even when it is not
   applied: the primary-header keyword ``FLUXCORR`` says whether it was applied,
   and ``FCAVAIL`` whether one was computed.

The spectrum without any correction is ``SPECTRUM_NOAPC`` in a file written with
``apply_flux_correction=False``, or ``SPECTRUM_NOAPC / FLUXCORR`` in a
flux-corrected file.

The primary header describes the star, the extraction and the corrections:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Keywords
     - Content
   * - ``OBJECT``, ``STARIDX``
     - star id and index in the star list of the pointing
   * - ``RA``, ``DEC``, ``RADESYS``
     - coordinates (ICRS, corrected if the astrometry was corrected)
   * - ``ASTCORR``, ``RA_ORIG``, ``DEC_ORIG``
     - astrometry corrected, and the coordinates before the correction
   * - ``XCEN``, ``YCEN``
     - centroid in the cube (pixels, 0-based)
   * - ``POINTING``, ``CUBEFILE``, ``PSMVER``
     - pointing code, datacube and pySpecMUSE version
   * - ``APERRAD``, ``SKYRIN``, ``SKYROUT``
     - extraction aperture and sky annulus radii (pixels)
   * - ``APCORR``
     - aperture correction applied
   * - ``FLUXCORR``, ``FCAVAIL``
     - flux correction applied, and computed
   * - ``FCCAT``, ``FCASTCOR``
     - photometric catalogue(s), and whether the astrometry was corrected first
   * - ``FCMAGSAT``, ``FCMINSN``, ``FCMAXLSN``
     - saturation limit and signal-to-noise check (``min_sn_thres``, ``max_low_sn``)
   * - ``FCORDER``, ``FCEXTRAP``, ``FCWEIGHT``, ``FCMETH``
     - order of the fit, extrapolation, synthetic photometry weighting, band-offset method
   * - ``FCLMIN``, ``FCLMAX``, ``FCCi``
     - wavelength range of the fit and coefficients: dmag = Σ FCCi λ\ :sup:`i` (mag, Å)
   * - ``FCNBAND``
     - number of bands
   * - ``FCCATi``, ``FCBANDi``, ``FCSYSi``
     - catalogue, name and magnitude system of band i
   * - ``FCLAMi``, ``FCOFFi``, ``FCERRi``, ``FCNUMi``, ``FCFITi``
     - effective wavelength, offset, dispersion of the points, stars used, and
       whether the band entered the fit

Flux densities are in erg s\ :sup:`-1` cm\ :sup:`-2` Å\ :sup:`-1`. With
``write_tables=True`` the method also writes a catalogue of the files and,
when a correction was computed, its band and star tables, in ECSV format. By
default the tables are written only when all the stars are written, so that
writing a single star does not overwrite the catalogue of the pointing.


Reference data included in pySpecMUSE
-------------------------------------

The package includes, in ``pySpecMUSE/data/``, the reference data used by the
flux calibration. Each directory has a ``SOURCE.txt`` with its origin:

``gaia_edr3/``
   Gaia (E)DR3 G, BP and RP passbands and zero points (Riello et al. 2021), used
   by :py:func:`~pySpecMUSE.fluxcal.gaia_bands`.
``wfi/``
   ESO/MPG 2.2 m WFI V/89, Rc/162 and I/203 curves, full response and filter only,
   from the SVO Filter Profile Service, used by
   :py:func:`~pySpecMUSE.fluxcal.wfi_bands`.
``vega/``
   HST CALSPEC spectrum of Vega, ``alpha_lyr_stis_012`` (Bohlin et al. 2020), used
   by :py:func:`~pySpecMUSE.fluxcal.vega_zero_point` for the Vega zero points.
