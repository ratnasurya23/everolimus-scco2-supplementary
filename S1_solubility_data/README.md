# S1. Solubility dataset

| File | Content |
| --- | --- |
| `results_10mey_dataset.xls` | Original dataset. Sheet1 holds 16 drugs in scCO2: T, P, CO2 density, mole-fraction solubility y, molecular weight, melting point, Hansen dD, dP, dH. The `predict` sheet holds the 24 Everolimus points. |
| `results_10mey_dataset_revised.xlsx` | Corrected dataset used by every ML model and by the MD comparison with experiment. |

How to read the revised file:

- Yellow cells were corrected; the cell comment shows the original value.
- Green rows were added.
- The `Change_log` sheet lists every change and its source.
- CO2 densities are consistent with the Span-Wagner equation of state (NIST / CoolProp) at each row's T and P.

The revised file is built from the original by
[`code/ml/make_revised_excel.py`](../code/ml/make_revised_excel.py).
