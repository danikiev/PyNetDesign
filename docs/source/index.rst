.. _overview:

========
Overview
========

.. only:: html

   .. container:: pynetdesign-index-logo

      .. image:: _static/pynetdesign-logo.svg
         :alt: PyNetDesign logo
         :align: center
         :width: 520px

PyNetDesign is an open-source Python framework for testing and designing microseismic
monitoring networks in homogeneous velocity models.

PyNetDesign determines the **magnitude sensitivity** of a monitoring network, that is the
minimum moment magnitude that a given set of receivers can theoretically detect. It works
with conventional station networks and with distributed acoustic sensing (DAS) cables,
including both at the same time, and accounts for the directional sensitivity that makes
a DAS cable behave differently from a three-component station. Results are presented as
horizontal or vertical slices through a 3D grid of potential source locations.

The modelling API also provides synthetic geometry generators for borehole, surface and
dark-fibre layouts, so that trial networks can be built from code rather than from
hand-written tables.

The core algorithms are vectorized with `NumPy <https://numpy.org/>`_ or compiled with
`Numba <https://numba.pydata.org/>`_, input and output rely on
`Pandas <https://pandas.pydata.org/>`_, and visualization is based on
`Matplotlib <https://matplotlib.org/>`_ with perceptually uniform colour maps from
`cmcrameri <https://pypi.org/project/cmcrameri/>`_.

**Current PyNetDesign version:** |release|

.. only:: html

   **DOI:** |DOI| (:ref:`citing`)

   .. |DOI| image:: https://zenodo.org/badge/DOI/10.5281/zenodo.22695001.svg
      :alt: 10.5281/zenodo.22695001
      :target: https://doi.org/10.5281/zenodo.22695001

----

.. toctree::
   :maxdepth: 3
   :hidden:
   :caption: Contents

   self
   getting_started.rst
   methodology.rst
   examples/index.rst
   api/index.rst

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: Project

   citing.rst
   contributing.rst
   changelog.rst
   credits.rst

.. only:: html

   **Quick Links:**

   .. grid:: 1 2 2 2
      :gutter: 3

      .. grid-item-card::
         :link: getting_started
         :link-type: doc
         :link-alt: Getting started

         .. card-header::

            :fas:`play;pst-color-primary` **Getting Started**

         Install PyNetDesign and prepare geometry and velocity input files.

      .. grid-item-card::
         :link: methodology
         :link-type: doc
         :link-alt: Methodology

         .. card-header::

            :fas:`book;pst-color-primary` **Methodology**

         The theory behind the detectability calculation, phase by phase.

      .. grid-item-card::
         :link: examples/index
         :link-type: doc
         :link-alt: Examples

         .. card-header::

            :fas:`lightbulb;pst-color-primary` **Examples**

         Worked examples for station and DAS monitoring networks.

      .. grid-item-card::
         :link: api/index
         :link-type: doc
         :link-alt: API Reference

         .. card-header::

            :fas:`code;pst-color-primary` **API Reference**

         Reference documentation for every public function.

      .. grid-item-card::
         :link: citing
         :link-type: doc
         :link-alt: Citing

         .. card-header::

            :fas:`quote-right;pst-color-primary` **Citing**

         Find citation information and BibTeX entries for referencing PyNetDesign in your research.

      .. grid-item-card::
         :link: contributing
         :link-type: doc
         :link-alt: Contributing

         .. card-header::

            :fas:`code-pull-request;pst-color-primary` **Contributing**

         Report issues, propose changes and set up a development environment.

      .. grid-item-card::
         :link: changelog
         :link-type: doc
         :link-alt: Changelog

         .. card-header::

            :fas:`clock-rotate-left;pst-color-primary` **Changelog**

         Review release notes and notable changes across versions.

      .. grid-item-card::
         :link: credits
         :link-type: doc
         :link-alt: Credits

         .. card-header::

            :fas:`users;pst-color-primary` **Credits**

         Acknowledge authors, contributors and used libraries in the development of PyNetDesign.

   .. grid:: 1
      :gutter: 3

      .. grid-item-card::
         :link: _static/pynetdesign.pdf
         :link-alt: pdf

         .. card-header::

            :fas:`file-pdf;pst-color-primary` **Download as PDF**

         Download this documentation as a standalone :fas:`file-pdf` PDF file.
