Quickstart
==========

From the repository root, install the package into your active Python
environment.

.. code-block:: console

   python -m pip install .

For an editable installation with Jupyter, use
``python -m pip install -e ".[notebooks]"``. The commands on this page use
your own reduced data. See :doc:`inputs` for the expected FITS structure.

Extract spectra from one pointing
---------------------------------

Set ``data_dir`` and the three filenames to match your local files.
Construction reads the data, builds the cube WCS, and detects sources in
the I-band image unless you supply a source catalogue.

.. code-block:: python

   import os
   from pathlib import Path

   from pySpecMUSE import CubeMUSE

   data_dir = Path("/path/to/pointing")
   field = CubeMUSE({
       "code": "7",
       "datadir": str(data_dir) + os.sep,
       "default_names": False,
       "file": "WFM_Tr14_long_7_DATACUBE_FINAL.fits",
       "file_i_image": "WFM_Tr14_long_7_Cousins_I_IMAGE_FOV.fits",
       "file_v_image": "WFM_Tr14_long_7_Johnson_V_IMAGE_FOV.fits",
       "nproc": 1,
   })

   print(f"Detected {field.nstars} sources")
   field.extract_spectra([3], (10, 15), add_apc=False)
   star = field.stars[0]

   import matplotlib.pyplot as plt

   plt.plot(star.wl, star.spectrum)
   plt.xlabel(f"Wavelength ({field.cube_cunit3})")
   plt.ylabel("Extracted flux density")
   plt.show()

This uses a 3-pixel aperture and estimates the local sky in an annulus
from 10 to 15 pixels. Check that the source list contains the target and
that the aperture and annulus suit the data. The per-star outputs include
``spectrum``, ``sky``, ``sky_noise``, and ``rms_spectrum``.

Apply an aperture correction
----------------------------

Select isolated stars, inspect the I- and V-band curves of growth, and
estimate the wavelength-dependent correction before requesting it during
extraction. The calls below write diagnostic PDFs in the current working
directory.

.. code-block:: python

   field.set_stars_for_apc()
   field.curve_of_growth_iv()
   field.set_apc_values(radii=(3, 10), skyrad=(10, 15))
   field.extract_spectra([3], (10, 15), add_apc=True)
   corrected_flux = field.stars[0].corrected_spectrum

Use the same small aperture radius for the correction and extraction.

Calibrate the fluxes and write the spectra
------------------------------------------

Correct the astrometry against Gaia, compute the flux correction from Gaia and
WFI photometry, and write the spectra of one star with and without the
correction. The noise of the spectra (``rms_spectrum``, computed by
``extract_spectra``) gives the errors of the synthetic magnitudes and the
signal-to-noise check of the calibration stars.

.. code-block:: python

   from pySpecMUSE import gaia_bands, wfi_bands

   field.correct_astrometry(reference="gaia", write_gaia=True)
   field.compute_flux_correction(
       [{"table": "gaia", "bands": gaia_bands(), "mag_range": (None, 16.5)},
        {"table": "Trumpler14.VEGA", "name": "WFI", "bands": wfi_bands(),
         "ra_col": "RA", "dec_col": "Dec"}],
       read_gaia=True, max_sep_arcsec=0.5, fit_order=1)
   field.write_spectra_fits(outdir="spectra/", stars=0,
                            filename_template="spectrum_{id}_fluxcorr.fits")
   field.write_spectra_fits(outdir="spectra/", stars=0, apply_flux_correction=False,
                            filename_template="spectrum_{id}_nofluxcorr.fits")

See :doc:`astrometry` for the registration of the coordinates, and
:doc:`fluxcal` for the flux calibration, the selection of the calibration stars
and the content of the FITS files.
