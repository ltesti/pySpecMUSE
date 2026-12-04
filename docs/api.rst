API reference
=============

CubeMUSE
--------

.. autoclass:: pySpecMUSE.CubeMUSE.CubeMUSE
   :members: wcs, correct_astrometry, set_stars_for_apc, curve_of_growth_iv,
             set_apc_values, extract_spectra, compute_rms_spectra,
             compute_flux_correction, plot_flux_correction, reset_flux_correction,
             write_spectra_fits

StarMUSE
--------

.. autoclass:: pySpecMUSE.StarMUSE.StarMUSE
   :members: skycoo, plot_star_summary

VISTA and Gaia registration
---------------------------

.. autofunction:: pySpecMUSE.vista_gaia_astrocorr.run_pipeline

.. autofunction:: pySpecMUSE.vista_gaia_astrocorr.query_gaia

.. autofunction:: pySpecMUSE.vista_gaia_astrocorr.gaia_table_filename

.. autofunction:: pySpecMUSE.vista_gaia_astrocorr.write_gaia_table

.. autofunction:: pySpecMUSE.vista_gaia_astrocorr.read_gaia_table

Flux correction
---------------

.. autofunction:: pySpecMUSE.fluxcal.compute_flux_correction

.. autofunction:: pySpecMUSE.fluxcal.make_band

.. autofunction:: pySpecMUSE.fluxcal.gaia_bands

.. autofunction:: pySpecMUSE.fluxcal.wfi_bands

.. autofunction:: pySpecMUSE.fluxcal.read_wfi_passbands

.. autofunction:: pySpecMUSE.fluxcal.read_photometric_catalog

.. autofunction:: pySpecMUSE.fluxcal.read_filter_curve

.. autofunction:: pySpecMUSE.fluxcal.ab_zero_point

.. autofunction:: pySpecMUSE.fluxcal.vega_zero_point

.. autofunction:: pySpecMUSE.fluxcal.read_vega_spectrum

.. autofunction:: pySpecMUSE.fluxcal.read_gaia_passbands

.. autofunction:: pySpecMUSE.fluxcal.read_gaia_zero_points

.. autofunction:: pySpecMUSE.fluxcal.synthetic_flux

.. autofunction:: pySpecMUSE.fluxcal.synthetic_flux_error

.. autofunction:: pySpecMUSE.fluxcal.plot_flux_correction

.. autofunction:: pySpecMUSE.fluxcal.plot_flux_correction_stars

FITS output
-----------

.. autofunction:: pySpecMUSE.spectra_io.write_star_fits
