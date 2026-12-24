.. _citing:

======
Citing
======

If you use PyNetDesign in your research, please cite it as follows:

| **Anikiev, D. (2026).** *PyNetDesign: a Python framework for microseismic monitoring network design.* Zenodo.
| https://doi.org/10.5281/zenodo.22695001

.. admonition:: In BibTeX format for the collective DOI
   :class: tip
   :collapsible: closed

   .. code-block:: bibtex

      @software{Anikiev2026PyNetDesign,
         author    = {Anikiev, Denis},
         title     = {{PyNetDesign}: a {P}ython framework for microseismic monitoring network design},
         year      = {2026},
         publisher = {Zenodo},
         doi       = {10.5281/zenodo.22695001},
         url       = {https://github.com/danikiev/PyNetDesign}
      }

The DOI above represents all versions, and will always resolve to the latest one.
To cite a particular version of PyNetDesign, please use the following format, for example
for version 1.0.1:

| **Anikiev, D. (2026).** *PyNetDesign: a Python framework for microseismic monitoring network design (1.0.1).* Zenodo.
| https://doi.org/10.5281/zenodo.22695002

.. admonition:: In BibTeX format for a specific version
   :class: tip
   :collapsible: closed

   .. code-block:: bibtex

      @software{Anikiev2026PyNetDesignVersion,
         author    = {Anikiev, Denis},
         title     = {{PyNetDesign}: a {P}ython framework for microseismic monitoring network design},
         year      = {2026},
         publisher = {Zenodo},
         version   = {1.0.1},
         license   = {MIT},
         doi       = {10.5281/zenodo.22695002},
         url       = {https://github.com/danikiev/PyNetDesign}
      }

Earlier release
===============

Version 1.0.0 was deposited manually, before the automated GitHub to Zenodo integration
was enabled, and therefore belongs to a separate Zenodo lineage. It is cross-linked to
the current record and remains citable on its own:

| **Anikiev, D. (2025).** *PyNetDesign: a Python framework for microseismic monitoring network design (v1.0.0)* [Computer software]. Zenodo.
| https://doi.org/10.5281/zenodo.14945917

.. warning::

   The detectable magnitudes of versions 1.0.1 and 1.1.0 are about 0.7 to 1.9 units too
   high, because their moment formula takes the noise level, which is an amplitude in
   time, for a value of a spectrum. The moment formula of version 1.0.0 gives magnitudes
   that are up to 0.4 units too low. Before you cite or reuse results of these versions,
   please compute them again with a later version. See the :ref:`changelog` and
   `issue #30 <https://github.com/danikiev/PyNetDesign/issues/30>`_.
