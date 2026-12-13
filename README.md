# PPIKB compact reader

Source code for version 1.0.2 of the reproducibility package accompanying *Evaluating machine learning generalisation under distribution shift: a matched-support and reference-relative benchmark for protein–peptide affinity prediction*.

## Reproduce the numerical results

Download the ZIP for this version from Zenodo at <https://doi.org/10.5281/zenodo.25149017>. It contains `reproduce.py`, `benchmark.sqlite` and a README with the full list of checks. Unzip the three files into the same directory. Run the script there with Python 3.12:

```sh
python reproduce.py
```

The default checks use only the Python standard library and run offline. The bootstrap checks use NumPy and run separately:

```sh
python -m pip install numpy
python reproduce.py --intervals
```

The code in this repository matches the script in the Zenodo ZIP. The repository does not contain the SQLite database. The script recalculates numerical results from stored predictions, including the main comparisons, additive contrasts, fixed-budget comparisons, three-seed ensemble summaries and the post hoc mixes in Table S5B. Model training and figure generation fall outside its scope.

The same Zenodo record also hosts the companion `PPIKB_S5_50_Sequence_Audit_v2.zip` for Supplementary Table S14. The companion contains its own code, inputs and execution record.

## Cite this version

Cite the version 1.0.2 Zenodo record in work that uses this package.

### Citation and attribution

Ercüment Yılmaz. *Evaluating machine learning generalisation under distribution shift: a matched-support and reference-relative benchmark for protein–peptide affinity prediction.*

¹ Karadeniz Technical University, Faculty of Science, Department of Software Development, Trabzon, Türkiye  
² Yılmaz Bilişim R&D Consulting Software Engineering and Services Trade Limited Company, Trabzon, Türkiye

Source measurements: Ning Zhu, Yanyu Ming, Chengyun Zhang, Sen Cao, Jingjing Guo, Yaling Wu and Hongliang Duan, PPIKB, Figshare v5. The source workbook was cleaned, filtered and grouped for this benchmark. Source measurements, assays, sequences and bibliographic fields retain upstream attribution and applicable terms. Cite UniProt for relevant accessions and sequence information. [Figshare dataset](https://doi.org/10.6084/m9.figshare.31082407.v5) · [Source dataset licence](https://creativecommons.org/licenses/by/4.0/) · [Database article](https://doi.org/10.1038/s41597-026-07962-1) · [UniProt terms](https://www.uniprot.org/api-documentation/support-data)


## Licences

Copyright (c) 2026 Ercüment Yılmaz. The Python source is licensed under GPL-3.0-only. See `LICENSE`. The original text of this README is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
