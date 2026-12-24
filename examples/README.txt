.. _examples:

Examples
--------

This chapter showcases the capabilities of PyNetDesign through practical, hands-on
scenarios. Whether you are laying out a monitoring network, evaluating its magnitude
sensitivity or visualizing the result, these examples give step-by-step guidance.
Designed to be both educational and practical, the chapter bridges the gap between the
theory of the :ref:`methodology` chapter and real-world application.

The examples cover fifteen test cases in a homogeneous velocity model:

1. Simple station geometry with 3 surface stations in the form of a triangle, from :cite:t:`Hallo2012`
2. Simple station geometry with 4 surface stations in the form of a triangle with 1 station in the center
3. Simple DAS geometry with 1 vertical borehole
4. Combined geometry with 3 surface stations in the form of a triangle and 2 DAS cables in vertical boreholes
5. Geometry with a DAS cable in an inclined borehole
6. Geometry with a DAS cable in a twice inclined borehole
7. A 1-km-long DAS cable in a vertical borehole with 1 m channel spacing and constant noise, the homogeneous benchmark of a downhole DAS monitoring study
8. Geometry with a DAS cable in a deep vertical borehole and noise decreasing with depth
9. Geometry with a single station above a DAS cable in a deep vertical borehole and noise constant along the borehole
10. Geometry with a single station above a DAS cable in a deep vertical borehole and noise decreasing with depth
11. The 3 surface stations of test case 1 and the DAS cable of test case 3, with the corner frequency from the magnitude of the event (option ``stress_drop``)
12. The DAS cable of test case 3, with the detection by the P or the S wave (option ``detection_phases``)
13. The 3 surface stations and the 2 DAS cables of test case 4, with the detection by any or by every geometry, each with its own number of receivers (option ``gd_mode``)
14. The 3 surface stations of test case 1 and the DAS cable of test case 3, with the free-surface factor of each receiver for the angle of incidence and its depth (option ``fs_factor``)
15. Four surface stations, from :cite:t:`HalloEisner2013`, and the DAS cable of test case 3, for events with a known source mechanism (option ``source_mechanism``)

.. only:: html

    Gallery of examples:
