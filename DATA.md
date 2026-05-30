# Data availability

The ADNI-derived imaging data used in this project are not redistributed in this repository.

Data used in the study are available from the Alzheimer’s Disease Neuroimaging Initiative (ADNI) database upon application and approval:

```text
https://adni.loni.usc.edu/
```

Expected local data layout:

```text
project_root/
  vbm_data.xlsx
  GM/
    <subject>.nii
```

`vbm_data.xlsx` must contain a `subject` column and a binary `label` column, where `1 = AD` and `0 = MCI`.

The CAT12 gray matter maps are expected to be modulated normalized gray matter maps.
