# neonorm: normalization to MNI from neonates to adults

neonorm brings T1w brain scans of any age, from newborns to adults, into one space (MNI152NLin2009cSym), so that brains of different ages can be compared voxel by voxel.

## Why

Registering an infant brain directly to an adult template often fails: the infant brain is smaller, shaped differently and has a different contrast. The usual fix is a chain of age-specific templates (e.g. the [UNC BCP 4D atlas](https://www.nitrc.org/projects/uncbcp_4d_atlas/)), but every step of such a chain can add a systematic bias that later looks like a developmental effect. neonorm uses the chain only where it is needed, and builds its steps from many scans instead of template-to-template registrations:

- **below 6 months**: the scan is registered to the BCP template of its age, then brought to MNI in monthly steps up to the 6-month template and one step to MNI. Each step is the average transform of many BCP scans of that age (the avgsubj warp).
- **from 6 months on**: the scan is registered directly to MNI.

## Quick start

1. Install neonorm (below).
2. Run `docs/tutorials/1.quickstart_pipeline.ipynb` on your scans.
3. Check the results with `docs/tutorials/1.quickstart_qc.ipynb`.

## What the pipeline does

![The neonorm pipeline: skull stripping, bias correction, and normalization to MNI by age (the average-subject warp through the monthly BCP templates below 6 months, direct registration from 6 months on), giving the log Jacobian at MNI](docs/figures/neonorm_pipeline.png)

*neonorm runs everything up to the log Jacobian at MNI; the voxelwise normative model (top right) is the next step and is not part of this repository.*

`Script/neonorm.py` works on one scan at a time:

1. **Preprocessing** (`neonorm.preprocess`): a brain mask with SynthStrip (below 12 months together with the infant model) or your own mask; skull stripping; bias correction (N4) inside the brain mask with the settings of antsBrainExtraction (intensities truncated to the 0.01-0.999 quantiles, `N4BiasFieldCorrection -x <brain mask> -s 4 -c [50x50x50x50,1e-7] -b [200]`).
2. **Normalization to MNI** (`neonorm.normalize_4d`), by age as above: registration with `antsRegistrationSyN.sh -t s -r 4 -g 0.1` (ANTs 2.6.5), starting from a rotation search against the BCP template of the nearest month (`rotation_init=False`: from the centres of mass, for heads that lie upright; see `1.quickstart_pipeline.ipynb`, section 1). All transforms are combined into one field; the T1 is moved with it in one interpolation, and the log Jacobian determinant (geometric) is computed from the same field.

`neonorm.pipeline` runs both steps as one job, on a Slurm cluster or on a computer without Slurm (e.g. a Mac).

**QC** (`neonorm_eval.pipeline_qc`, one more job per scan): it finds the cerebellum of the scan (SUITPy), moves the brain mask and the cerebellum to MNI, measures how well they match MNI (T1 correlation, Dice and HD95 of brain and cerebellum, folding), draws a QC figure and flags the scans that differ from reference scans of the same age. You then decide which scans to use.

## Tutorials

| `docs/tutorials/` | what |
|---|---|
| `1.quickstart_pipeline.ipynb` | run the pipeline on one scan and on a dataset |
| `1.quickstart_qc.ipynb` | check the results and decide which scans to use |
| `2.synthstrip_vs_manual_mask.ipynb` | if you have manual brain masks: compare them with SynthStrip |

The example scans (`example/`) are two infants from the open Baby Open Brains dataset (CC-BY-4.0; source and citation in `example/README.md`).

## Installation

On a Linux server or a Mac with conda and FSL (`FSLDIR` set), and FreeSurfer if you have it (`FREESURFER_HOME` set):

```bash
bash Script/setup_neonorm.sh /path/to/toolbox/neonorm [user@server:/path/to/NeonatalNormalization/templates]
source /path/to/toolbox/neonorm/neonorm_env.sh
```

`setup_neonorm.sh` installs the conda environment `neonorm` (`environment.yml`), ANTs 2.6.5 and the SynthStrip models, checks the templates and writes `neonorm_env.sh` (`source` it in your shell; the tutorials and the jobs do this for you). Running it again skips what is already installed.

- Without FreeSurfer (e.g. on a Mac), it installs `mri_synthstrip` on its own.
- The template steps of the avgsubj warp (needed for scans below 6 months; not in git) are downloaded from the [GitHub release](https://github.com/WangYaping19970211/NeonatalNormalization/releases/tag/template-steps-v1) (about 1 GB). The optional second argument copies them from a computer that has them instead (a path or `user@server:/path`).
- On an older Linux, choose another ANTs build with `ANTS_PLATFORM` (e.g. `centos7-X64-gcc`).
- To check the setup: `python Script/neonorm.py --check`.

| Software | Version validated | Used for |
|---|---|---|
| [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) | 6.0.6.2 | `fslreorient2std` |
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) | 8.0.0 | `mri_synthstrip` |
| [ANTs](https://github.com/ANTsX/ANTs) | 2.6.5 (release binaries; required) | N4, registration, transforms, log Jacobian |
| SynthStrip models | `synthstrip.1.pt` (md5 `27f86a16f396ac6db3023c2f70b97ae1`), `synthstrip.infant.1.pt` (md5 `37a6e0fa34adec4ab4ffba22de551595`, in this repository) | brain mask |
| Python packages | `environment.yml` (Python 3.12.2, ANTsPy 0.6.1, SUITPy 2.0.1, ...) | N4, rigid T2-to-T1 registration, SUITPy cerebellum (QC) |

**ANTs version**: neonorm only runs with ANTs 2.6.5, because other versions can change the results of the registration, N4 and the Jacobian. If it finds another version, run `setup_neonorm.sh` again with the same folder (it adds ANTs 2.6.5), or set `ANTSPATH` in `neonorm_env.sh` to the bin folder of an ANTs 2.6.5; then `source neonorm_env.sh` again (in a notebook: restart the kernel). Run scans processed with another version again. A new ANTs version is accepted only if its log Jacobians differ from the current ones no more than two runs of the current version differ from each other; 2.6.5 was checked this way against 2.6.2.

**Without the setup script**, neonorm finds the tools through `FSLDIR`, `FREESURFER_HOME`, `ANTSPATH` or the `PATH`, and the data through `NEONORM_SYNTHSTRIP_MODELS` (a folder with both models), `NEONORM_BCP_TEMPLATES` and `NEONORM_MNI_TEMPLATE`; `NEONORM_NTHREADS` sets the CPU threads. Most have a command-line option too (`python Script/neonorm.py -h`).

## Command line

```bash
python Script/neonorm.py --check                                         # the setup: what was found, what is missing
python Script/neonorm.py --pipeline sub-001_T1w.nii.gz 4.5 out/sub-001    # steps 1 and 2
python Script/neonorm.py --preprocess sub-001_T1w.nii.gz 4.5 out/sub-001  # step 1
python Script/neonorm.py --normalize_4d out/sub-001/sub-001_T1w_brain_n4.nii.gz 4.5 out/sub-001      # step 2
python Script/neonorm_eval.py --pipeline_qc out/sub-001                                              # the QC
```

- The second argument is the age at scan in **months**; it chooses the SynthStrip model, the templates and the way to MNI. From postmenstrual age in weeks: `neonorm.age_months_from_pma(pma_weeks)` (0 before 40 weeks).
- Step 1 options: `--prefix` (the start of the output names; default: the T1 name without `_T1w.nii.gz`), `--brain_mask` (your own mask instead of SynthStrip; give the run its own prefix, e.g. `<id>_manual_mask`), `--redo_from orient|brain_mask|n4` (make that part and all after it again; default: only what is missing), `--t2` (optional: the T2 of the session, aligned to the T1 and processed with its mask).
- Step 2 options: `--start_tpl` (the BCP template the avgsubj warp starts from, up to BCP06M; only below 7.5 months), `--end_tpl` (default MNI; another one only for the direct way), `--no_inverse` (delete the inverse warps to save space), `--no_rotation_init` (start from the centres of mass instead of the rotation search; also with `--pipeline`). The registration alone, to templates of your choice: `--direct_normalize --templates ...`.
- In Python (the tutorials): `neonorm.pipeline`, `neonorm.preprocess` and `neonorm.normalize_4d` each submit one job per scan (`use_slurm=True`: a Slurm job; `False`: a job on this computer, `local_parallel` at a time). The logs are in `<out_dir>/log/`.

## Outputs

In `out_dir`; the inputs are only read. `<stem>` = `<prefix>_<way>[-<months of the path>]_to-MNI152NLin2009cSym`, e.g. `sub-001_avgsubj-01-02-03-04-05-06_to-MNI152NLin2009cSym` (below 6 months) or `sub-001_direct_to-MNI152NLin2009cSym`.

| File | What |
|---|---|
| `<stem>_T1w.nii.gz` | the scan at MNI (skull-stripped, bias-corrected) |
| `<stem>_logjd.nii.gz` | the log Jacobian determinant at MNI: the local volume of the scan relative to MNI |
| `<stem>.json` | the way to MNI, the transforms and every ANTs command |
| `<prefix>_T1w_brain_mask.nii.gz`, `<prefix>_T1w_brain_n4.nii.gz` | step 1: the brain mask; the skull-stripped, bias-corrected T1 (in the space of the scan) |
| `<prefix>_T2w_brain_n4.nii.gz`, `<prefix>_T2w_rigid2T1.nii.gz`, `_0GenericAffine.mat` | step 1, only with `--t2`: the T2, skull-stripped and bias-corrected, on the T1 grid, and its transform |
| `<prefix>_preprocess.json` | step 1: inputs, software versions, the parts made |
| `<prefix>_direct_to-<template>_0GenericAffine.mat`, `_1Warp.nii.gz` | step 2: scan -> template (apply as `[warp, affine]`) |
| `<prefix>_direct_to-<template>_1InverseWarp.nii.gz` | step 2: template -> scan (apply as `[affine, inverse warp]`, the affine inverted); deleted with `--no_inverse` |
| `<prefix>_direct_to-<template>_Warped.nii.gz` | step 2: the T1 in template space |
| `<prefix>_direct_normalize.json` | step 2: the registration commands |
| `<prefix>_pipeline_qc.json`, `<stem>_qc.png` | QC: the values at MNI, the QC figure |
| `<stem>_brain_mask.nii.gz`, `<stem>_cerebellum_dseg.nii.gz`, `<prefix>_cerebellum_suitpy_from-brain-N4_dseg.nii.gz` | QC: the brain mask and the cerebellum at MNI; the cerebellum in the space of the scan |
| `log/<prefix>_*.out` | the logs of the jobs |

## Repository structure

```
NeonatalNormalization/
├── environment.yml                  # Python environment of neonorm
├── docs/tutorials/                  # the tutorials (above) and example/ (two Baby Open Brains infants)
├── Script/
│   ├── neonorm.py                   # the pipeline (command line and Python functions)
│   ├── neonorm_eval.py              # the QC (and the evaluation functions of the paper)
│   ├── setup_neonorm.sh             # one-time setup (above)
│   ├── notebook_clean_filter.py     # for contributors: git filter that commits the tutorials without outputs
│   ├── data/                        # QC reference (summary values, no IDs), template checksums
│   └── skullstrip/synthstrip/model/synthstrip.infant.1.pt   # SynthStrip infant model (not in FreeSurfer)
└── templates/                       # BCP 4D atlas (T1, mask, cerebellum) and MNI152NLin2009cSym;
                                     #   the template steps (tpl_xfm_build/) via setup_neonorm.sh
```
