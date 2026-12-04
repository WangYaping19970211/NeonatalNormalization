"""neonorm: spatial normalisation of T1w (+ optional T2w) MRI from neonates to adults, optimised for the first months of
life; one scan at a time. This module is the pipeline only; its QC and the evaluation of the project: neonorm_eval.py.

The pipeline: pipeline, preprocess and normalize_4d each submit one job per scan (use_slurm=True: Slurm; False: this
computer, in the background); the jobs run the command line below (the computations _pipeline, _preprocess,
_normalize_4d); for many scans call them in a loop (or the job arrays submit_*_array of the project notebooks):
    pipeline(t1, age_months, out_dir, ...)       steps 1 and 2 one after the other (--pipeline; submit_pipeline_array)
    1. preprocess(t1, age_months, out_dir, t2, prefix, brain_mask, redo_from, n4_region)
                                                 preprocessing in three parts, once per brain mask, writes
                                                 <prefix>_preprocess.json (--preprocess; submit_preprocess_array):
       1a orient                                 the T1 (and T2) in the standard orientation (fslreorient2std,
                                                 temporary copies only); with a T2: the rigid T2 on the T1 grid
       1b synthstrip_age_specific / own_brain_mask
                                                 SynthStrip brain mask (< 12 months: default OR infant model; from 12
                                                 months: default model), or an own mask
       1c n4correction_and_head2brain            N4BiasFieldCorrection (n4_region: in the brain mask, or of the whole
                                                 head first), skull stripping, of the
                                                 T1 and, if given, of the rigid T2 -> <prefix>_T1w_brain_n4.nii.gz
    2. normalize_4d(t1_brain, age_months, out_dir, prefix, start_tpl, end_tpl)
                                                 normalisation to MNI by age (--normalize_4d; submit_normalize_4d_array):
       direct_normalize                          antsRegistrationSyN.sh (-r 4 -g 0.1, SYN_ARGS) of the N4 T1 of step 1:
                                                 below 6 months to the BCP template of the nearest month, from 6
                                                 months on to MNI (whole-head fixed image)
       then scan_to_mni                          below 6 months the avgsubj warp (monthly steps to BCP06M, then MNI),
                                                 from 6 months on direct: all transforms composed into one field on
                                                 the MNI grid; the T1 moved with it; geometric log Jacobian;
                                                 the brain mask, cerebellum and values at MNI: neonorm_eval

Software (see README.md): FSL (fslreorient2std), FreeSurfer (mri_synthstrip) with the SynthStrip default and infant
models, ANTs (antsRegistrationSyN.sh, N4BiasFieldCorrection, ImageMath; steps 1c-2) and the Python packages of
environment.yml (ANTsPy, SUITPy, ...). Settings that depend on the computer are read from the command line, then from
environment variables, then the defaults below:
    FSLDIR                          FSL installation (or fslreorient2std on the PATH)
    FREESURFER_HOME                 FreeSurfer installation (or mri_synthstrip on the PATH)
    ANTSPATH                        ANTs bin folder with antsRegistrationSyN.sh, N4BiasFieldCorrection, ImageMath
                                    (else antsRegistrationSyN.sh on the PATH)
    NEONORM_SYNTHSTRIP_MODELS    folder with synthstrip.1.pt and synthstrip.infant.1.pt
                                    (default: $FREESURFER_HOME/models, which has no infant model)
    NEONORM_NTHREADS             CPU threads (default: SLURM_CPUS_PER_TASK, else the tool defaults)
    NEONORM_BCP_TEMPLATES        UNC BCP 4D atlas folder (<NN>Month/BCP-<NN>M-T1.nii.gz, -Mask.nii.gz)
    NEONORM_MNI_TEMPLATE         templateflow folder tpl-MNI152NLin2009cSym (res-1 desc-brain_T1w and desc-brain_mask)
Check the setup with:  python neonorm.py --check

Usage:
    python neonorm.py --pipeline <t1> <age_months> <out_dir> [--t2 <t2>] [--prefix <prefix>] [--brain_mask <mask>]
                      [--start_tpl <template>] [--end_tpl <template>]                               (steps 1 and 2)
    python neonorm.py --preprocess <t1> <age_months> <out_dir> [--t2 <t2>] [--prefix <prefix>] [--brain_mask <mask>]
                      [--redo_from <part>] [--n4_region brain|head]       (step 1; --preprocess optional: the default)
    python neonorm.py --normalize_4d <prefix>_T1w_brain_n4.nii.gz <age_months> [<out_dir>] [--prefix <prefix>]
                      [--start_tpl <template>] [--end_tpl <template>]                                      (step 2)
    python neonorm.py --direct_normalize <prefix>_T1w_brain_n4.nii.gz <age_months> [<out_dir>] [--templates ...]
                                                                                       (the registration alone)
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

__version__ = '0.1.0'

HERE = Path(__file__).resolve().parent
SYNTHSTRIP_MODELS = {'synthstrip': 'synthstrip.1.pt', 'synthstrip_infant': 'synthstrip.infant.1.pt'}
UNION_BELOW_MONTHS = 12  # brain mask: synthstrip OR synthstrip_infant below, synthstrip (default model) from here on
# Normalisation: BCP template of the nearest atlas month and MNI below this age, MNI only from it on. Evaluation phase:
# every age (inf); planned: 6.
AGE_TEMPLATE_BELOW_MONTHS = float('inf')
BCP_MONTHS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 18, 21, 24, 36, 48, 60)  # months of the UNC BCP 4D atlas
# Registration settings (since 2026-11-25, notebook 8, 8.10-8.12): every registration antsRegistrationSyN.sh -t s with
# SyN CC radius 4 and gradient step 0.1 (the script defaults before ANTs 2.6.0, which changed them to 2 / 0.2; the
# settings of the voxelwise N model), the fixed image of the registrations to MNI the whole-head MNI T1 (the BCP
# templates have no whole-head T1: skull-stripped as before), the log Jacobian geometric (CreateJacobianDeterminantImage
# ... 1 1, as the N model). SETTINGS is written into every registration and scan_to_mni json; is_current() compares it.
SYN_ARGS = ['-r', '4', '-g', '0.1']
ANTS_VERSION = '2.6.5'  # the ANTs of steps 1c-3 (since 2026-11-25; notebook 8, 8.13: as 2.6.2 with the same settings)
# A newer ANTs: first as notebook 8, 8.13 (a few scans: the current version twice, the new one once); change only if the
# new version differs from the current one by no more than two runs of the current version (logJD r, mean |diff|, T1 r)
JACOBIAN_ARGS = (1, 1)  # CreateJacobianDeterminantImage <dim> <field> <out> doLogJacobian useGeometric
REGISTRATION = 'antsRegistrationSyN.sh -t s ' + ' '.join(SYN_ARGS)
# Step 1c: the N4 follows the skull strip (since 2026-11-27, notebook 8, 8.16): n4_region 'brain' for the SynthStrip
# mask (and own masks): the brain mask first, then N4 inside it (the whole-head N4 left a bias field inside the brain
# of 18 % of the BCP scans below 24 months); 'head' for the antsBrainExtraction mask (ants_wb): N4 of the whole head
# first, as antsBrainExtraction of the N model (notebook 8, 8.14). Truncation and N4 parameters the same in both.
N4_REGIONS = {'brain': 'skull stripping, then N4 inside the brain mask (truncation and N4 parameters of antsBrainExtraction)',
              'head': 'N4 of the whole head as antsBrainExtraction, then skull stripping'}
N4_REGION_DEFAULT = 'brain'  # SynthStrip, the default brain mask of step 1b
N4_ORDER = N4_REGIONS['head']  # 2026-11-25 to 2026-11-27: every scan
N4_TRUNCATE = (0.01, 0.999, 256)  # ImageMath TruncateImageIntensity before N4, as antsBrainExtraction.sh (the N model)
N4_ARGS = ['-s', '4', '-c', '[50x50x50x50,0.0000001]', '-b', '[200]']  # N4 parameters of antsBrainExtraction.sh
SETTINGS = ('2026-11-27: ANTs 2.6.5, N4 with the skull strip (SynthStrip: in the brain mask; antsBrainExtraction: '
            'whole head), antsRegistrationSyN.sh -r 4 -g 0.1, MNI fixed = whole-head T1, geometric log Jacobian')
# SETTINGS of before whose registrations of templates (tpl2tpl, no N4) are the same as with SETTINGS
SETTINGS_TEMPLATES_SAME = ('2026-11-25: ANTs 2.6.5, N4 of the whole head as antsBrainExtraction before skull stripping, '
                           'antsRegistrationSyN.sh -r 4 -g 0.1, MNI fixed = whole-head T1, geometric log Jacobian',)
MNI_NAME = 'MNI152NLin2009cSym'
SHOW_TOOL_OUTPUT = False  # True: steps 2-3 print every command and its full output (set by the command line, e.g. Slurm logs)


# ---------------------------------------------------------------------------
# The pipeline: pipeline (steps 1 and 2), preprocess (step 1), normalize_4d (step 2); the functions they use follow
# ---------------------------------------------------------------------------

AVGSUBJ_BELOW_MONTHS = 6.0    # normalize_4d: below this age the avgsubj warp to MNI, from it on direct (paper, Fig. 2f;
                              # until 2026-11-30 5.0; notebook 5, 5.1: direct still failed in 2 of 34 BCP scans of 5-6
                              # months, in none of 682 scans from 6 months on)
START_TPL_BELOW_MONTHS = 7.5  # normalize_4d: a start_tpl only below this age (the ages of the avgsubj step BCP06M ->
                              # MNI, notebook 6, EXIT_AGES 6.0-7.5); an older scan goes directly to end_tpl
EXIT_TPL = 'BCP06M'           # the last BCP template of the avgsubj warp, then one step to MNI
XFM_ROOT = HERE.parent / 'templates' / 'tpl_xfm_build'  # the template steps of the avgsubj warp (setup_neonorm.sh)


def pipeline(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None, start_tpl=None,
             end_tpl=MNI_NAME, xfm_root=None, keep_inverse=True, use_slurm=True, local_parallel=1, setup=None,
             n4_region=N4_REGION_DEFAULT, rotation_init=True):
    """The whole pipeline for one scan as one job: step 1, preprocess, then step 2, normalize_4d, from the T1w (+ T2w)
    as acquired to end_tpl (default MNI). use_slurm True (default): a Slurm job (sbatch); False (no Slurm, e.g. a
    Mac): a job on this computer, in the background (_run_local: one queue, local_parallel jobs at a time). Returns at
    once (the job runs on); for a dataset call it once per scan. The arguments of the steps: those of preprocess (t1,
    age_months, out_dir, t2, prefix, brain_mask, redo_from, n4_region) and of normalize_4d (start_tpl, end_tpl, xfm_root,
    keep_inverse, rotation_init); the rules of start_tpl are checked here, before the job. setup: the shell line that prepares the
    software in the job (default: source $NEONORM_ENV_FILE, if set). The job runs `neonorm.py --pipeline` (_pipeline);
    script and log <out_dir>/log/<prefix>_pipeline.sh / .out. Returns {'prefix', 'job_id', 'script', 'log', ...}."""
    _check_steps(age_months, start_tpl, end_tpl, xfm_root, prefix or default_prefix(t1))
    return _submit_one(pipeline_job_script(t1, age_months, out_dir, t2=t2, prefix=prefix, brain_mask=brain_mask,
                                           redo_from=redo_from, start_tpl=start_tpl, end_tpl=end_tpl,
                                           keep_inverse=keep_inverse, setup=_setup(setup), xfm_root=xfm_root,
                                           n4_region=n4_region, rotation_init=rotation_init),
                       use_slurm, local_parallel)


def preprocess(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None, use_slurm=True,
               local_parallel=1, setup=None, n4_region=N4_REGION_DEFAULT):
    """Step 1 of the pipeline for one scan as one job (_preprocess; use_slurm, local_parallel, setup as pipeline).
    Script and log <out_dir>/log/<prefix>_preprocess.sh / .out. Returns {'prefix', 'job_id', 'script', 'log', ...}."""
    return _submit_one(preprocess_job_script(t1, age_months, out_dir, t2=t2, prefix=prefix, brain_mask=brain_mask,
                                             setup=_setup(setup), redo_from=redo_from, n4_region=n4_region),
                       use_slurm, local_parallel)


def normalize_4d(t1_brain, age_months, out_dir=None, prefix=None, start_tpl=None, end_tpl=MNI_NAME, xfm_root=None,
                 keep_inverse=True, use_slurm=True, local_parallel=1, setup=None, rotation_init=True):
    """Step 2 of the pipeline for one scan as one job (_normalize_4d; use_slurm, local_parallel, setup as pipeline);
    the rules of start_tpl are checked here, before the job. Script and log <out_dir>/log/<prefix>_normalize_4d.sh /
    .out. Returns {'prefix', 'job_id', 'script', 'log', ...}."""
    _check_steps(age_months, start_tpl, end_tpl, xfm_root,
                 prefix or Path(t1_brain).name.replace('_T1w_brain_n4.nii.gz', ''))
    return _submit_one(normalize_4d_job_script(t1_brain, age_months, out_dir, prefix=prefix, start_tpl=start_tpl,
                                               end_tpl=end_tpl, keep_inverse=keep_inverse, setup=_setup(setup),
                                               xfm_root=xfm_root, rotation_init=rotation_init), use_slurm, local_parallel)


def _check_steps(age_months, start_tpl, end_tpl, xfm_root, prefix):
    """Before a job of pipeline / normalize_4d: the rules of start_tpl (_way_4d) and, for the avgsubj warp, its
    template steps in xfm_root (default XFM_ROOT): <xfm_root>/avgsubj/<a>_avgsubj_to-<b>.json and _Warp.nii.gz of
    every step of the path; a FileNotFoundError names what is missing."""
    way, path, _, _, _ = _way_4d(age_months, start_tpl, end_tpl, prefix)
    root = Path(xfm_root or XFM_ROOT) / 'avgsubj'
    missing = [f'{a}_avgsubj_to-{b}' for a, b in zip(path, path[1:] + [MNI_NAME])
               if not ((root / f'{a}_avgsubj_to-{b}.json').exists() and (root / f'{a}_avgsubj_to-{b}_Warp.nii.gz').exists())]
    if way == 'avgsubj' and missing:
        raise FileNotFoundError(f'{prefix}: {age_months:.2f} months goes by the avgsubj warp, but {root} lacks '
                                f'{", ".join(missing)} (.json and _Warp.nii.gz): get the template steps with '
                                'setup_neonorm.sh (it downloads them), or set xfm_root')


LOCAL_QUEUE = Path(os.environ.get('NEONORM_LOCAL_QUEUE') or Path.home() / '.neonorm_queue')  # jobs without Slurm


def _setup(setup):
    """The setup line of a job: setup, or `source $NEONORM_ENV_FILE` if that is set (the tutorials set it)."""
    if setup is not None:
        return setup
    env = os.environ.get('NEONORM_ENV_FILE')
    return f'source {shlex.quote(env)}' if env else ''


def _submit_one(job, use_slurm, local_parallel):
    """Submits the job script of `job` (a dict of a *_job_script): Slurm (sbatch) or this computer (_run_local)."""
    if use_slurm:
        if not shutil.which('sbatch'):
            raise RuntimeError('sbatch not found: no Slurm on this computer, use use_slurm=False')
        job['job_id'] = _sbatch(job['script'])
    else:
        job['job_id'] = _run_local(job['script'], job['log'], local_parallel)
    print(f"{job['prefix']}: job {job['job_id']}, log {job['log']}", flush=True)
    return job


def _run_local(script, log, local_parallel=1):
    """A job without Slurm: the job script goes into the queue LOCAL_QUEUE (NEONORM_LOCAL_QUEUE, default
    ~/.neonorm_queue), which one background process on this computer runs with bash, in the order of submission,
    local_parallel at a time (that of the process when it started; it ends when the queue is empty), each job with
    its share of the CPU threads of this computer (NEONORM_LOCAL_THREADS = CPUs // local_parallel; memory: up to
    about 9 GB per job). Its messages: a
    line per job started in <LOCAL_QUEUE>/runner.out. Returns 'local-<name of the queue file>'."""
    import time
    q = LOCAL_QUEUE
    q.mkdir(parents=True, exist_ok=True)
    name = f'{time.time_ns()}_{Path(script).stem}.job'
    (q / name).write_text(f'{script}\t{log}\n')
    runner, pid_file = q / 'runner.sh', q / 'runner.pid'
    runner.write_text('\n'.join([
        '#!/bin/bash', '# the jobs of neonorm without Slurm (neonorm._run_local): the *.job files of this folder in order',
        f'cd {shlex.quote(str(q))}', 'while true; do', '    next=$(ls *.job 2>/dev/null | head -1)',
        '    if [ -z "$next" ]; then', '        if [ -z "$(jobs -rp)" ]; then rm -f runner.pid; exit 0; fi',
        '        sleep 5; continue', '    fi',
        '    while [ "$(jobs -rp | wc -l)" -ge "$NEONORM_LOCAL_PARALLEL" ]; do sleep 5; done',
        "    IFS=$'\\t' read -r script out < \"$next\"", '    mv "$next" "${next%.job}.started"',
        '    echo "$(date \'+%F %T\') $script"', '    bash "$script" > "$out" 2>&1 &', 'done']) + '\n')
    alive = False
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), 0)
            alive = True
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    if not alive:
        with open(q / 'runner.out', 'a') as out:
            p = subprocess.Popen(['bash', str(runner)], stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                 env={**os.environ, 'NEONORM_LOCAL_PARALLEL': str(int(local_parallel)),
                                      'NEONORM_LOCAL_THREADS': str(max(1, (os.cpu_count() or 1) // int(local_parallel)))})
        pid_file.write_text(str(p.pid))
    return f'local-{name}'


def _pipeline(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None, start_tpl=None,
             end_tpl=MNI_NAME, xfm_root=None, keep_inverse=True, n4_region=N4_REGION_DEFAULT, rotation_init=True):
    """The computation of pipeline (in its job; command line --pipeline): from the T1w (+ T2w) as acquired to end_tpl
    (default MNI): step 1, _preprocess,
    then step 2, _normalize_4d, one after the other (each can also run alone). Arguments: those of preprocess (t1,
    age_months, out_dir, t2, prefix, brain_mask, redo_from) and of normalize_4d (start_tpl, end_tpl, xfm_root,
    keep_inverse); the rules of start_tpl are checked before step 1. Command line --pipeline; as jobs (Slurm, or this computer: use_slurm=False):
    submit_pipeline_array. Returns {'preprocess': the json of step 1, 'normalize_4d': the dict of normalize_4d}."""
    prefix = prefix or default_prefix(t1)
    _way_4d(age_months, start_tpl, end_tpl, prefix)  # an error here, before step 1, if start_tpl is not allowed
    prepro = _preprocess(t1, age_months, out_dir, t2=t2, prefix=prefix, brain_mask=brain_mask, redo_from=redo_from,
                         n4_region=n4_region)
    norm = _normalize_4d(Path(out_dir) / f'{prefix}_T1w_brain_n4.nii.gz', age_months, out_dir, prefix=prefix,
                        start_tpl=start_tpl, end_tpl=end_tpl, xfm_root=xfm_root, keep_inverse=keep_inverse,
                        rotation_init=rotation_init)
    return {'preprocess': prepro, 'normalize_4d': norm}


def _preprocess(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None,
                n4_region=N4_REGION_DEFAULT):
    """The computation of preprocess (in its job; command line --preprocess): step 1 of the pipeline, preprocessing
    of one scan for one brain mask, in three parts (no QC here; the brain mask
    is checked by direct_norm_qc, after the registrations):
      1a. orient: the T1 (and T2) in the standard orientation (fslreorient2std; temporary copies only, deleted at the
          end); with a T2, the T2 registered rigidly to the T1 (whole head; one rigid T2 per scan, rigid_t2_file:
          <prefix>_T2w_reorient_rigid2T1.nii.gz of notebook 2 if it exists, else <prefix>_T2w_rigid2T1.nii.gz, and its
          _0GenericAffine.mat);
      1b. brain_mask, <prefix>_T1w_brain_mask.nii.gz (only the mask; the skull stripping is in 1c, after the N4):
          SynthStrip (synthstrip_age_specific; below UNION_BELOW_MONTHS the default OR the infant model) or, with
          brain_mask, an own mask (own_brain_mask: on the T1 as acquired, reoriented like the T1, made binary); its
          entry in the json stays 'skull_strip';
      1c. n4correction_and_head2brain: N4 of the whole head, then skull stripping, of the T1 (and of the rigid T2),
          <prefix>_T1w_brain_n4.nii.gz (and <prefix>_T2w_brain_n4.nii.gz), the input of step 2.
    Which parts run: redo_from None (default): from the first part whose output is missing (preprocess_outputs), the
    parts before it are kept; nothing if all exist. redo_from a part of PREPROCESS_STEPS: that part and all after it
    again (outputs overwritten), the parts before it kept. Once a part runs, all after it run too, as they depend on it.
    The reorientation (temporary) is made in every run.
    t1, t2 (optional): the images as acquired (whole head, any orientation); age_months: age at scan in months (chooses
    the SynthStrip models and, in step 2, the BCP templates); prefix: default from the T1 name; a run with an own mask
    needs a prefix of its own (e.g. <id>_manual_mask), so that the SynthStrip run of the scan stays next to it (it
    shares the scan's rigid T2). Writes <prefix>_preprocess.json in out_dir (inputs, software, 'steps_run', 'orient',
    'skull_strip', 'head2brain'; the entries of kept parts from the earlier json, if any) and returns its content."""
    prefix = prefix or default_prefix(t1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    old_json = out_dir / f'{prefix}_preprocess.json'
    old = json.loads(old_json.read_text()) if old_json.exists() else {}
    if redo_from is None:
        have = preprocess_outputs(out_dir, prefix, t1, t2)
        first = next((k for k, p in enumerate(PREPROCESS_STEPS) if not have[p]), len(PREPROCESS_STEPS))
    elif redo_from in PREPROCESS_STEPS:
        first = PREPROCESS_STEPS.index(redo_from)
    else:
        raise ValueError(f'redo_from must be None or one of {PREPROCESS_STEPS}, not {redo_from!r}')
    run = PREPROCESS_STEPS[first:]
    if not run:
        print(f'{prefix}: step 1 done before (all outputs exist); nothing run', flush=True)
        return old
    _require(need_infant='brain_mask' in run and brain_mask is None and age_months < UNION_BELOW_MONTHS)
    log = {'inputs': {'t1': str(t1), 't2': str(t2) if t2 else None, 'age_months': float(age_months), 'prefix': prefix,
                      'brain_mask': str(brain_mask) if brain_mask else None, 'n4_region': n4_region},
           'software': environment_info(), 'redo_from': redo_from, 'steps_run': list(run)}
    print(f'{prefix}: step 1, parts run: {", ".join(run)}', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        o = orient(t1, t2, out_dir, prefix, tmp_dir=tmp, register_t2='orient' in run)  # 1a kept: rigid T2 of before
        log['orient'] = {k: v for k, v in o.items() if k not in ('t1', 't2')}  # t1, t2: temporary files
        if 'brain_mask' in run:
            log['skull_strip'] = (own_brain_mask(brain_mask, o['t1'], out_dir, prefix) if brain_mask
                                  else synthstrip_age_specific(o['t1'], age_months, out_dir, prefix))
        else:  # 1b kept
            mask = out_dir / f'{prefix}_T1w_brain_mask.nii.gz'
            if not mask.exists():
                raise FileNotFoundError(f"{prefix}: {mask.name} missing: run redo_from 'brain_mask' (or None)")
            log['skull_strip'] = {**old.get('skull_strip', {}), 'brain_mask': str(mask), 'kept': True}
        log['head2brain'] = n4correction_and_head2brain(o['t1'], log['skull_strip']['brain_mask'], o.get('t2_on_t1'),
                                                        out_dir, prefix, n4_region=n4_region)
    with open(old_json, 'w') as f:
        json.dump(log, f, indent=2, default=str)
    return log


def _normalize_4d(t1_brain, age_months, out_dir=None, prefix=None, start_tpl=None, end_tpl=MNI_NAME, xfm_root=None,
                 keep_inverse=True, rotation_init=True):
    """The computation of normalize_4d (in its job; command line --normalize_4d): step 2 of the pipeline, one scan to
    end_tpl (default MNI) by age (paper, Fig. 2f), with direct_normalize and scan_to_mni:
      - below AVGSUBJ_BELOW_MONTHS (6 months): registration to start_tpl (default: the BCP template of the nearest
        month, bcp_template), then the avgsubj warp (way 'avgsubj') in monthly steps along the BCP templates to
        EXIT_TPL (BCP06M) and one step to MNI;
      - from 6 months on: registration directly to end_tpl (way 'direct').
    start_tpl: only below START_TPL_BELOW_MONTHS (7.5 months, the ages of the avgsubj step BCP06M -> MNI), a BCP
    template up to BCP06M to start the avgsubj warp from (e.g. BCP06M for a scan of 6.5 months); from 7.5 months on
    it is an error, as the scan goes directly to end_tpl. The avgsubj warp ends at MNI; with another end_tpl (direct
    only) the scan is registered to it and not moved to MNI. With a T2 in step 1 (<prefix>_T2w_brain_n4.nii.gz), the
    T2 is moved to MNI with the same field, <stem>_T2w.nii.gz (the registration uses the T1 only). keep_inverse: True (default) keeps
    <prefix>_direct_to-<template>_1InverseWarp.nii.gz (template -> scan; about 230 MB, needed to build the avgsubj
    template steps from the scans, e.g. BCP, HCP-D); False deletes it after the run (to save space for a new dataset;
    later, if needed: a numerical inverse of the warp, ants.invert_displacement_field, or the registration again).
    t1_brain, age_months, out_dir, prefix, rotation_init: as direct_normalize (rotation_init False: the centre-of-mass
    start, no rotation search; for a dataset whose heads lie upright in the field of view and where the search picks
    wrong rotations, e.g. dHCP: notebook 9, 9.2); xfm_root: the template steps (default XFM_ROOT).
    Prints the scan, its age, the templates and the way. Command line --normalize_4d (--no_inverse); as jobs (Slurm, or this computer: use_slurm=False):
    submit_normalize_4d_array. Returns {'prefix', 'age_months', 'start_tpl', 'end_tpl', 'way', 'path', 'normalize'
    (the json of direct_normalize), 'to_mni' (the json of scan_to_mni; None if end_tpl is not MNI)}."""
    t1_brain = Path(t1_brain)
    prefix = prefix or t1_brain.name.replace('_T1w_brain_n4.nii.gz', '')
    out_dir = Path(out_dir) if out_dir else t1_brain.parent
    way, path, templates, start_tpl, given = _way_4d(age_months, start_tpl, end_tpl, prefix)
    start = f"start {start_tpl} ({'given' if given else 'nearest month'}), " if start_tpl else ''
    steps = ' -> '.join(['scan'] + path + [end_tpl])
    print(f'{prefix}: {age_months:.2f} months, {start}end {end_tpl}; {way}: {steps}', flush=True)
    norm = direct_normalize(t1_brain, age_months, out_dir, prefix=prefix, templates=templates, rotation_init=rotation_init)
    t2_brain = (norm.get('head2brain') or {}).get('t2_brain')  # with a T2 in step 1: moved to MNI too
    extra = {'t2': (t2_brain, 'T2w.nii.gz', 'Linear', 'float')} if t2_brain and Path(t2_brain).exists() else None
    mni = (scan_to_mni(out_dir / f'{prefix}_direct_normalize.json', way, path, xfm_root=xfm_root or XFM_ROOT, extra=extra)
           if end_tpl == MNI_NAME else None)
    if not keep_inverse:
        _remove_inverse(out_dir / f'{prefix}_direct_normalize.json', templates)
    return {'prefix': prefix, 'age_months': float(age_months), 'start_tpl': start_tpl, 'end_tpl': end_tpl, 'way': way,
            'path': path, 'normalize': norm, 'to_mni': mni}


def _remove_inverse(normalize_json, templates):
    """keep_inverse=False of normalize_4d: deletes <prefix>_direct_to-<template>_1InverseWarp.nii.gz of `templates`
    and records it in normalize_json ('inverse_warp': None, 'inverse_warp_removed')."""
    nj = Path(normalize_json)
    log = json.loads(nj.read_text())
    for name in templates:
        reg = log['normalize'][name]
        f = reg.get('inverse_warp')
        if f and Path(f).exists():
            Path(f).unlink()
        reg['inverse_warp'] = None
        reg['inverse_warp_removed'] = ('keep_inverse=False (normalize_4d): template -> scan by a numerical inverse of '
                                       'the warp (ants.invert_displacement_field) or by registering again')
    nj.write_text(json.dumps(log, indent=2, default=str))


def _way_4d(age_months, start_tpl=None, end_tpl=MNI_NAME, prefix='scan'):
    """The way of normalize_4d by age: (way, path, templates of the registration, start_tpl, start_tpl given). Raises a
    ValueError for a start_tpl the rules do not allow (normalize_4d)."""
    chain = adjacent_chain()  # BCP00M, BCP01M, ..., BCP60M, MNI
    if start_tpl is not None and age_months >= START_TPL_BELOW_MONTHS:
        raise ValueError(f'{prefix}: {age_months:.2f} months: from {START_TPL_BELOW_MONTHS} months on a scan goes '
                         f'directly to {end_tpl}, no start_tpl')
    given = start_tpl is not None
    if not given and age_months < AVGSUBJ_BELOW_MONTHS:
        start_tpl = bcp_template(age_months)['name']
    if start_tpl is None:
        return 'direct', [], [end_tpl], None, False
    if start_tpl not in chain[:chain.index(EXIT_TPL) + 1]:
        raise ValueError(f'{prefix}: start_tpl {start_tpl}: the avgsubj warp starts at a BCP template up to {EXIT_TPL}')
    if end_tpl != MNI_NAME:
        raise ValueError(f'{prefix}: the avgsubj warp ends at {MNI_NAME}, not at {end_tpl}')
    return 'avgsubj', chain[chain.index(start_tpl):chain.index(EXIT_TPL) + 1], [start_tpl], start_tpl, given


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def find_tool(name, home_var, subdirs):
    """Executable `name`: on the PATH, else in $home_var/<subdir>; None if not found."""
    found = shutil.which(name)
    if found:
        return found
    home = os.environ.get(home_var)
    for sub in subdirs if home else ():
        p = Path(home) / sub / name
        if p.exists():
            return str(p)
    return None


def fslreorient2std():
    return find_tool('fslreorient2std', 'FSLDIR', ['share/fsl/bin', 'bin'])


def mri_synthstrip():
    return find_tool('mri_synthstrip', 'FREESURFER_HOME', ['bin'])


def ants_registration_syn():
    """antsRegistrationSyN.sh: in $ANTSPATH (or $ANTSPATH/bin) if set, else on the PATH; None if not found."""
    home = os.environ.get('ANTSPATH')
    for d in ([Path(home), Path(home) / 'bin'] if home else []):
        if (d / 'antsRegistrationSyN.sh').exists():
            return str(d / 'antsRegistrationSyN.sh')
    return shutil.which('antsRegistrationSyN.sh')


def _ants_env():
    """Environment for antsRegistrationSyN.sh, which calls antsRegistration and PrintHeader from its own folder."""
    d = str(Path(ants_registration_syn()).parent)
    return dict(os.environ, ANTSPATH=d + os.sep, PATH=d + os.pathsep + os.environ.get('PATH', ''))


def _run(cmd, env=None):
    """Run a command and return its output (stdout and stderr). With SHOW_TOOL_OUTPUT the command and its output are
    printed line by line as it runs; otherwise it is quiet and the output is shown only if it fails."""
    cmd = [str(c) for c in cmd]
    if SHOW_TOOL_OUTPUT:
        print('$ ' + ' '.join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    out = []
    for line in proc.stdout:
        out.append(line)
        if SHOW_TOOL_OUTPUT:
            print(line, end='', flush=True)
    if proc.wait():
        tail = '' if SHOW_TOOL_OUTPUT else ''.join(out)[-5000:]
        raise RuntimeError(f'{Path(cmd[0]).name} failed ({proc.returncode}):\n{" ".join(cmd)}\n{tail}')
    return ''.join(out)


def _section(title):
    if SHOW_TOOL_OUTPUT:
        print(f'\n===== {title} =====', flush=True)


ANTS_COMMANDS = None  # a list: run_ants appends every command line it runs (scan_to_mni saves them in its json)


def run_ants(tool, *args):
    """Run an ANTs command-line tool from the folder of antsRegistrationSyN.sh (see _run for its output)."""
    script = ants_registration_syn()
    if not script:
        raise RuntimeError('ANTs not found: set ANTSPATH to the ANTs bin folder (see README.md)')
    cmd = [Path(script).parent / tool, *args]
    if ANTS_COMMANDS is not None:
        ANTS_COMMANDS.append(shlex.join(str(c) for c in cmd))
    return _run(cmd, env=_ants_env())


def ants_version():
    """'2.6.2' from antsRegistration --version next to antsRegistrationSyN.sh; None if not found."""
    script = ants_registration_syn()
    if not script:
        return None
    r = subprocess.run([str(Path(script).parent / 'antsRegistration'), '--version'], capture_output=True, text=True)
    return r.stdout.split('Version:')[1].split()[0] if 'Version:' in r.stdout else None


def ants_release(v):
    """The release of an ANTs version string: '2.6.5' of '2.6.5' (Linux binaries) or '2.6.5-gfdce4d2' (macOS binaries,
    with the build); None stays None."""
    m = re.match(r'\d+(\.\d+)*', v or '')
    return m.group(0) if m else v


ANTS_FIX = 'run Script/setup_neonorm.sh again with the same folder (it installs ANTs {v} next to the old one and writes neonorm_env.sh with its ANTSPATH), or set ANTSPATH in neonorm_env.sh to the bin folder of an ANTs {v}; then restart the kernel / source neonorm_env.sh again'


def check_ants_version():
    """Raises if the ANTs of ANTSPATH is not ANTS_VERSION (steps 1c-3 all with one version)."""
    v = ants_version()
    if ants_release(v) != ANTS_VERSION:
        raise RuntimeError(f'ANTs {v} found ({ants_registration_syn()}), neonorm needs ANTs {ANTS_VERSION}: '
                           + ANTS_FIX.format(v=ANTS_VERSION))
    return v


def synthstrip_model(method):
    """Model file of 'synthstrip' or 'synthstrip_infant' (None if not found)."""
    folders = [os.environ.get('NEONORM_SYNTHSTRIP_MODELS'),
               os.path.join(os.environ['FREESURFER_HOME'], 'models') if os.environ.get('FREESURFER_HOME') else None]
    for d in folders:
        if d and (Path(d) / SYNTHSTRIP_MODELS[method]).exists():
            return str(Path(d) / SYNTHSTRIP_MODELS[method])
    return None


def n_threads():
    n = (os.environ.get('NEONORM_NTHREADS') or os.environ.get('SLURM_CPUS_PER_TASK')
         or os.environ.get('NEONORM_LOCAL_THREADS'))  # a job without Slurm: its share of the threads (_run_local)
    return int(n) if n else None


def bcp_template(age_months, bcp_dir=None):
    """BCP template (skull-stripped) of the nearest month of BCP_MONTHS, the older one if two are equally near (folder
    from bcp_dir or NEONORM_BCP_TEMPLATES):
    {'name': 'BCP03M', 't1', 'mask', 'cerebellum'}; 'cerebellum' is <...>-T1_cerebellum_suitpy_dseg.nii.gz, the medoid of
    bcp_template_cerebellum (None if missing)."""
    bcp_dir = Path(bcp_dir or os.environ['NEONORM_BCP_TEMPLATES'])
    m = min(BCP_MONTHS, key=lambda month: (abs(month - age_months), -month))
    base = bcp_dir / f'{m:02d}Month' / f'BCP-{m:02d}M'
    cereb = Path(f'{base}-T1_cerebellum_suitpy_dseg.nii.gz')
    return _existing({'name': f'BCP{m:02d}M', 't1': f'{base}-T1.nii.gz', 'mask': f'{base}-Mask.nii.gz',
                      'cerebellum': str(cereb) if cereb.exists() else None})


def mni_template(mni_dir=None):
    """MNI152NLin2009cSym, 1 mm, templateflow folder (from mni_dir or NEONORM_MNI_TEMPLATE): 't1' is the skull-stripped
    <...>_res-1_desc-brain_T1w.nii.gz (templateflow T1w x desc-brain_mask, made once with ImageMath m; templateflow has no
    skull-stripped T1w), 'mask' the desc-brain_mask; 'head' the whole-head templateflow <...>_res-1_T1w.nii.gz, the fixed
    image of the registrations to MNI (register_to_template; since 2026-11-25); 'cerebellum' is None if the folder has
    no <...>_res-1_cerebellum_mask.nii.gz."""
    base = Path(mni_dir or os.environ['NEONORM_MNI_TEMPLATE']) / f'tpl-{MNI_NAME}_res-1'
    cereb = Path(f'{base}_cerebellum_mask.nii.gz')
    tpl = _existing({'name': MNI_NAME, 't1': f'{base}_desc-brain_T1w.nii.gz', 'mask': f'{base}_desc-brain_mask.nii.gz',
                     'head': f'{base}_T1w.nii.gz', 'cerebellum': str(cereb) if cereb.exists() else None})
    if not Path(tpl['head']).exists():
        raise FileNotFoundError(f"MNI: missing the whole-head T1 {tpl['head']}")
    return tpl


def _existing(tpl):
    """tpl, after checking that its T1 and mask exist (a wrong template folder fails here, not in the registration)."""
    missing = [tpl[k] for k in ('t1', 'mask') if not Path(tpl[k]).exists()]
    if missing:
        raise FileNotFoundError(f"template {tpl['name']}: missing {', '.join(missing)}")
    return tpl


def normalization_targets(age_months, bcp_dir=None, mni_dir=None):
    """Templates of a scan: below AGE_TEMPLATE_BELOW_MONTHS (evaluation phase: every age) the BCP template of the
    nearest atlas month and MNI, else MNI."""
    return ([bcp_template(age_months, bcp_dir)] if age_months < AGE_TEMPLATE_BELOW_MONTHS else []) + [mni_template(mni_dir)]


def avgsubj_edges(age_months):
    """The avgsubj edges (a, b) of the adjacent chain whose age window contains the scan, as the sliding windows of
    the BCP atlas (Chen et al. 2022, NeuroImage 253:119097: template m from the scans of the months m-1 to m+1, not a
    hard age threshold): scan month = age rounded to the month; edge a -> b uses the scans with a <= scan month <= b
    (from the last BCP month on: BCP60M -> MNI). A scan of an atlas month is in the two edges that meet there, any
    other in one; it is registered to all templates of its edges (notebook 3, 3.1.0)."""
    month = np.floor(age_months + 0.5)
    ends = list(BCP_MONTHS) + [np.inf]
    chain = adjacent_chain()
    return [(chain[i], chain[i + 1]) for i in range(len(BCP_MONTHS)) if ends[i] <= month <= ends[i + 1]]


def direct_templates(age_months, bcp_dir=None):
    """Template names of the direct normalisation of a new scan (direct_normalize(templates=...)), so that every way
    to MNI can use it later (scan_to_mni) and it can join the avgsubj edges of its age: the BCP template of the nearest
    atlas month first (bcp_template: the main template of the QC, the start of tpl2tpl / avgsubj), the other templates
    of its avgsubj edges (avgsubj_edges: usually the two atlas months around the age, three at an atlas month), then
    MNI. E.g. 5.55 months: BCP06M, BCP05M, BCP07M, MNI; 13 months: BCP12M, BCP15M, MNI; 97 months: BCP60M, MNI."""
    names = [bcp_template(age_months, bcp_dir)['name']] + [t for e in avgsubj_edges(age_months) for t in e]
    return list(dict.fromkeys(names + [MNI_NAME]))


def age_months_from_pma(pma_weeks, term_weeks=40):
    """age_months of neonorm from the postmenstrual age at scan (weeks): the age after term, (PMA - term_weeks) x 7 /
    30.4375 days (as the BCP and dHCP ages, notebook 1), 0 before term (BCP00M is the youngest template, so a preterm
    scan before term is registered to BCP00M and BCP01M by direct_templates). Scalar or array."""
    return np.maximum(0, (np.asarray(pma_weeks, dtype=float) - term_weeks) * 7 / 30.4375)


def _find_up(path, rel):
    """First parent folder of `path` that contains `rel` (e.g. 'etc/fslversion'); None if none does."""
    for d in Path(path).resolve().parents:
        if (d / rel).exists():
            return d
    return None


def _md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def environment_info():
    """Software actually used (written to every json of neonorm, e.g. <prefix>_preprocess.json)."""
    info = {'neonorm': __version__, 'python': sys.version.split()[0]}
    # the version of the module imported: the package metadata can name another one when an environment holds
    # several of them (until 2026-11-03 the jsons had numpy 2.4.0, nibabel 5.3.3, torch 2.4.1 instead of the imported
    # 2.4.6, 5.3.2, 2.6.0; torch is not used)
    for p, module in [('antspyx', 'ants'), ('SUITPy', 'SUITPy'), ('nibabel', 'nibabel'), ('numpy', 'numpy'),
                      ('pandas', 'pandas'), ('scipy', 'scipy')]:
        try:
            info[p] = __import__(module).__version__
        except Exception:
            info[p] = None
    fsl = fslreorient2std()
    fsl_home = _find_up(fsl, 'etc/fslversion') if fsl else None
    info['fslreorient2std'] = fsl
    info['fsl_version'] = (fsl_home / 'etc' / 'fslversion').read_text().strip() if fsl_home else None
    ss = mri_synthstrip()
    fs_home = _find_up(ss, 'build-stamp.txt') if ss else None
    info['mri_synthstrip'] = ss
    info['freesurfer_version'] = (fs_home / 'build-stamp.txt').read_text().strip() if fs_home else None
    info['antsRegistrationSyN.sh'] = ants_registration_syn()
    info['ants_version'] = ants_version()
    for m in SYNTHSTRIP_MODELS:
        f = synthstrip_model(m)
        info[f'{m}_model'] = f
        info[f'{m}_model_md5'] = _md5(f) if f else None
    info['threads'] = n_threads()
    return info


def check_environment(need_infant=True, need_ants=True, verbose=False):
    """List of problems (empty = ready). need_ants: ANTs is needed for steps 2-3 only. verbose: print what was found."""
    problems = []
    if not fslreorient2std():
        problems.append('fslreorient2std not found: install FSL and set FSLDIR, or put fslreorient2std on the PATH')
    if not mri_synthstrip():
        problems.append('mri_synthstrip not found: install FreeSurfer (>= 7.4) and set FREESURFER_HOME, or put '
                        'mri_synthstrip on the PATH')
    if need_ants and not ants_registration_syn():
        problems.append(f'antsRegistrationSyN.sh not found: install ANTs {ANTS_VERSION} (Script/setup_neonorm.sh) and '
                        'set ANTSPATH to its bin folder')
    elif need_ants:
        for tool in ('antsRegistration', 'PrintHeader', 'N4BiasFieldCorrection', 'ImageMath'):
            if not (Path(ants_registration_syn()).parent / tool).exists():
                problems.append(f'{tool} not found next to antsRegistrationSyN.sh: use a complete ANTs installation')
        if (Path(ants_registration_syn()).parent / 'antsRegistration').exists() and ants_release(ants_version()) != ANTS_VERSION:
            problems.append(f'ANTs {ants_version()} found ({ants_registration_syn()}), neonorm needs ANTs {ANTS_VERSION}: '
                            + ANTS_FIX.format(v=ANTS_VERSION))
    for m in ['synthstrip'] + (['synthstrip_infant'] if need_infant else []):
        if not synthstrip_model(m):
            problems.append(f'{SYNTHSTRIP_MODELS[m]} not found: put it in a folder and set NEONORM_SYNTHSTRIP_MODELS '
                            '(see README.md)')
    for p in ['antspyx', 'SUITPy']:
        try:
            package_version(p)
        except PackageNotFoundError:
            problems.append(f'Python package {p} missing: create the environment of environment.yml')
    if verbose:
        for k, v in environment_info().items():
            print(f'{k:28s} {v}')
    return problems


def _require(need_infant):
    problems = check_environment(need_infant, need_ants=False)  # preprocess() does step 1
    if problems:
        raise RuntimeError('neonorm cannot run:\n  - ' + '\n  - '.join(problems))


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def _fsl_env():
    env = dict(os.environ, FSLOUTPUTTYPE='NIFTI_GZ')
    tool = fslreorient2std()
    if tool and 'FSLDIR' not in env and _find_up(tool, 'etc/fslversion'):
        env['FSLDIR'] = str(_find_up(tool, 'etc/fslversion'))  # fslreorient2std calls other FSL tools
    return env


def reorient(in_file, out_file):
    """fslreorient2std: lossless permutation / flip of the voxel axes to the MNI convention (world coordinates kept)."""
    subprocess.run([fslreorient2std(), str(in_file), str(out_file)], check=True, env=_fsl_env())
    return out_file


def is_standard_orientation(image):
    """True if fslreorient2std would not change the image (its transform is the identity)."""
    out = subprocess.run([fslreorient2std(), str(image)], capture_output=True, text=True, check=True, env=_fsl_env()).stdout
    return np.allclose(np.array(out.split(), dtype=float).reshape(4, 4), np.eye(4))


def synthstrip(t1, out_mask, method='synthstrip'):
    """SynthStrip brain mask; method 'synthstrip' (default model, with extra-axial CSF) or 'synthstrip_infant'."""
    cmd = [mri_synthstrip(), '-i', str(t1), '-m', str(out_mask), '--model', synthstrip_model(method)]
    if n_threads():
        cmd += ['-t', str(n_threads())]
    r = subprocess.run(cmd, capture_output=True, text=True)  # quiet; its output is shown only if it fails
    if r.returncode:
        raise RuntimeError(f'mri_synthstrip failed ({r.returncode}):\n{r.stdout}\n{r.stderr}')
    return out_mask


def _as_3d(img):
    import ants
    return ants.slice_image(img, axis=3, idx=0) if img.dimension == 4 else img


def _load_bool(path):
    return np.squeeze(np.asanyarray(nib.load(path).dataobj)) > 0


def default_prefix(t1):
    """'.../sub-001_T1w.nii.gz' -> 'sub-001'."""
    name = Path(t1).name
    for ext in ('.nii.gz', '.nii'):
        name = name[:-len(ext)] if name.endswith(ext) else name
    return name[:-len('_T1w')] if name.endswith('_T1w') else name


# ---------------------------------------------------------------------------
# Step 1 (preprocessing): 1a orientation, 1b brain mask, 1c N4 of the whole head + skull stripping (n4correction_and_head2brain)
# ---------------------------------------------------------------------------

def _same_grid(a, b):
    a, b = nib.load(a), nib.load(b)
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-3)


def _newer(out, src):
    """True if out exists and is not older than src (made from it before, so it can be reused)."""
    out = Path(out)
    return out.exists() and out.stat().st_mtime >= Path(src).stat().st_mtime


def rigid_t2_file(out_dir, prefix):
    """The one rigid T2 of a scan (on the T1 grid; its transform: the name with _0GenericAffine.mat instead of .nii.gz):
    <prefix>_T2w_reorient_rigid2T1.nii.gz if it exists (notebook 2, 1.3, skull_strip.prepare_scan: BCP, HCPD; the same
    ANTsPy rigid registration), else <prefix>_T2w_rigid2T1.nii.gz. A new rigid registration overwrites it, so a scan
    never has two."""
    nb2 = Path(out_dir) / f'{prefix}_T2w_reorient_rigid2T1.nii.gz'
    return nb2 if nb2.exists() else Path(out_dir) / f'{prefix}_T2w_rigid2T1.nii.gz'


def rigid_t2_to_t1(t1, t2, out_dir, prefix):
    """The T2 registered rigidly to the T1 (ANTsPy, whole head; part of 1a), on the T1 grid, into rigid_t2_file (and its
    transform). Returns {'t2_to_t1_transform', 't2_on_t1'}."""
    import ants
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    t1_img = _as_3d(ants.image_read(str(t1)))
    reg = ants.registration(fixed=t1_img, moving=_as_3d(ants.image_read(str(t2))), type_of_transform='Rigid')
    out = rigid_t2_file(out_dir, prefix)
    res = {'t2_to_t1_transform': str(out).replace('.nii.gz', '_0GenericAffine.mat'), 't2_on_t1': str(out)}
    shutil.copy(reg['fwdtransforms'][0], res['t2_to_t1_transform'])
    ants.image_write(reg['warpedmovout'], res['t2_on_t1'])
    return res


def existing_rigid_t2(out_dir, prefix, t1, t2):
    """The rigid T2 a scan has already, or None: its rigid_t2_file, else that of another run of step 1 of the scan with
    the same T1 and T2 (_rigid_t2_of_scan, e.g. the SynthStrip run for a run with an own mask). Returns {'t2_on_t1',
    't2_to_t1_transform', 't2_rigid_from'}."""
    own = rigid_t2_file(out_dir, prefix)
    if own.exists():
        return {'t2_on_t1': str(own), 't2_to_t1_transform': str(own).replace('.nii.gz', '_0GenericAffine.mat'),
                't2_rigid_from': 'kept'}
    other = _rigid_t2_of_scan(out_dir, t1, t2, prefix)
    if other:
        return {**{k: other[1].get(k) for k in ('t2_to_t1_transform', 't2_on_t1')}, 't2_rigid_from': str(other[0])}
    return None


def _rigid_t2_of_scan(out_dir, t1, t2, prefix=None):
    """The rigid T2 of an earlier run of step 1 in out_dir with the same T1 and T2 and another prefix than `prefix`
    (e.g. the SynthStrip run, for a run with an own mask): (its preprocess.json, its 'orient'), or None. It is reused
    only if it is not older than the T2."""
    for f in sorted(Path(out_dir).glob('*_preprocess.json')):
        if prefix and f.name == f'{prefix}_preprocess.json':
            continue
        log = json.loads(f.read_text())
        o = log.get('orient', {})
        if (log.get('inputs', {}).get('t1') == str(t1) and log['inputs'].get('t2') == str(t2) and o.get('t2_on_t1')
                and _newer(o['t2_on_t1'], t2)):
            return f, o
    return None


def orient(t1, t2=None, out_dir='.', prefix=None, tmp_dir=None, register_t2=False):
    """Part 1a of the preprocessing, orientation, and the T2 onto the T1. Images already in the standard
    (fslreorient2std) orientation are used as they are; others are reoriented (lossless axis permutation / flip, world
    coordinates unchanged) to <prefix>_<T1w|T2w>_reorient.nii.gz in tmp_dir (preprocess: a temporary folder, as only 1b
    and 1c use them; default out_dir). With a T2: the rigid T2 the scan has already (existing_rigid_t2: its
    rigid_t2_file, or that of another run of the scan, so that the runs of a scan differ in the brain mask only), or,
    if there is none, on another grid or register_t2, the T2 registered rigidly to the T1 now (whole head,
    rigid_t2_to_t1, into rigid_t2_file: one rigid T2 per scan). Returns {'t1': path to use, 't2': path to use or None,
    't1_reoriented': bool, 't2_reoriented': bool; with a T2 also 't2_to_t1_transform', 't2_on_t1', 't2_rigid_from'
    ('kept', the preprocess.json whose rigid T2 is reused, or None = registered now)}.
    Until 2026-11-12 the reoriented images were kept in out_dir, and before that day the rigid T2 was part of 1b."""
    prefix = prefix or default_prefix(t1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tmp_dir) if tmp_dir else out_dir
    res = {}
    for mod, img in (('t1', t1), ('t2', t2)):
        if img is None:
            res[mod], res[f'{mod}_reoriented'] = None, False
        elif is_standard_orientation(img):
            res[mod], res[f'{mod}_reoriented'] = str(img), False
        else:
            dst = tmp_dir / f'{prefix}_{mod.upper()}w_reorient.nii.gz'
            reorient(img, dst)
            res[mod], res[f'{mod}_reoriented'] = str(dst), True
    if res['t2'] is not None:
        kept = None if register_t2 else existing_rigid_t2(out_dir, prefix, t1, t2)
        if kept and _same_grid(kept['t2_on_t1'], res['t1']):
            res.update(kept)
        else:
            res.update(rigid_t2_to_t1(res['t1'], res['t2'], out_dir, prefix), t2_rigid_from=None)
    return res


def brain_mask_methods(age_months):
    """SynthStrip models whose masks are united into the brain mask at this age."""
    return ['synthstrip'] + (['synthstrip_infant'] if age_months < UNION_BELOW_MONTHS else [])


def synthstrip_age_specific(t1, age_months, out_dir='.', prefix=None):
    """Part 1b of the preprocessing, SynthStrip. t1: the T1 of orient (not skull-stripped). Brain mask from SynthStrip:
    below UNION_BELOW_MONTHS the default model OR the infant model (the infant model alone excludes extra-axial CSF; the
    union keeps the cerebellum where the default model cuts it), from UNION_BELOW_MONTHS on the default model,
    <prefix>_T1w_brain_mask.nii.gz. Its QC is part of direct_norm_qc. Returns {'age_months', 'brain_mask_rule',
    'brain_mask'}."""
    prefix = prefix or default_prefix(t1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {'age_months': float(age_months)}
    with tempfile.TemporaryDirectory() as tmp:
        masks = {}
        for m in brain_mask_methods(age_months):
            f = os.path.join(tmp, f'{m}_mask.nii.gz')
            synthstrip(t1, f, m)
            masks[m] = _load_bool(f)
        ref = nib.load(os.path.join(tmp, 'synthstrip_mask.nii.gz'))
        brain = np.any(list(masks.values()), axis=0)
        res['brain_mask_rule'] = 'synthstrip OR synthstrip_infant' if len(masks) > 1 else 'synthstrip'
        res['brain_mask'] = str(out_dir / f'{prefix}_T1w_brain_mask.nii.gz')
        nib.save(nib.Nifti1Image(brain.astype(np.uint8), ref.affine, ref.header), res['brain_mask'])
    return res


def own_brain_mask(brain_mask, t1, out_dir='.', prefix=None):
    """Part 1b of the preprocessing with an own brain mask instead of SynthStrip (e.g. drawn or corrected by hand on the
    T1 as acquired). t1: the T1 of orient. The mask, if not in the standard orientation, is reoriented like the T1
    (fslreorient2std); it must then be on the grid of t1 (no resampling here); binary, every non-zero voxel (also a
    skull-stripped T1 given as the mask). Saved as <prefix>_T1w_brain_mask.nii.gz (uint8). Prints what it did. Returns
    {'brain_mask_rule': 'own', 'brain_mask', 'given', 'reoriented', 'binarized'}."""
    prefix = prefix or default_prefix(t1)
    out = Path(out_dir) / f'{prefix}_T1w_brain_mask.nii.gz'
    res = {'brain_mask_rule': 'own', 'brain_mask': str(out), 'given': str(brain_mask)}
    with tempfile.TemporaryDirectory() as tmp:
        res['reoriented'] = not is_standard_orientation(brain_mask)
        mask = reorient(brain_mask, Path(tmp) / 'mask_reorient.nii.gz') if res['reoriented'] else brain_mask
        if not _same_grid(mask, t1):
            raise ValueError(f'{prefix}: the brain mask {brain_mask} is not on the grid of the T1 (shape and affine, also '
                             'after the orientation check): bring it to the T1 as acquired first (no resampling here)')
        img = nib.load(mask)
        data = np.squeeze(np.asanyarray(img.dataobj))
        res['binarized'] = not np.isin(np.unique(data), (0, 1)).all()
        nib.save(nib.Nifti1Image((data > 0).astype(np.uint8), img.affine, img.header), out)
    print(f'{prefix}: own brain mask {brain_mask}: {"reoriented like the T1, " if res["reoriented"] else ""}on the grid '
          f'of the T1, {"made binary (non-zero voxels), " if res["binarized"] else ""}-> {out}', flush=True)
    return res


# ---------------------------------------------------------------------------
# Step 1c and step 2: N4 and skull stripping, registration, to MNI
# ---------------------------------------------------------------------------


def n4correction_and_head2brain(t1, brain_mask, t2=None, out_dir=None, prefix=None, n4_region=N4_REGION_DEFAULT):
    """Part 1c of the preprocessing (until 2026-11-12 a part of direct_normalize): skull stripping and bias
    correction of the T1 of orient and, if given, of the T2. t2 (optional; the registration is T1 only for now, the T2
    is prepared for a later T1 + T2 normalisation): the T2 already on the T1 grid, not skull-stripped (the rigid T2 of
    1a, <prefix>_T2w_rigid2T1.nii.gz, whole head; no new registration). ANTs, the truncation and N4 parameters of
    antsBrainExtraction.sh (the N model; N4_TRUNCATE, N4_ARGS); where the bias field is estimated follows the skull strip,
    n4_region (N4_REGIONS; n4_then_mask):
      'brain' (default; SynthStrip and own masks): the brain mask first, then truncation and N4 inside it (-x)
      'head' (the antsBrainExtraction mask, ants_wb): N4 of the whole head as antsBrainExtraction, then the brain mask
    History: until 2026-11-24 skull stripping first and N4 in the mask with the default N4 parameters; 2026-11-25 to
    2026-11-27 the whole head for every scan (notebook 8, 8.14: closer to the N model, r 0.96 vs 0.91 with its logJD at
    8-18 years); since 2026-11-27 with the skull strip (notebook 8, 8.16: the whole-head N4 left a bias field inside the
    brain of 18 % of the BCP scans below 24 months, with lower T1 r and a smaller SUITPy cerebellum).
    Saved in out_dir (default: the folder of t1): <prefix>_T1w_brain_n4.nii.gz (input of step 2 and of later
    analyses) and <prefix>_T2w_brain_n4.nii.gz (on the T1 grid). Returns {'t1_brain', 't2_brain'} ('t2_brain' None
    without a T2)."""
    prefix = prefix or default_prefix(t1)
    out_dir = Path(out_dir) if out_dir else Path(t1).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    check_ants_version()
    if n4_region not in N4_REGIONS:
        raise ValueError(f'n4_region must be one of {tuple(N4_REGIONS)}, not {n4_region!r}')
    res = {'t1_brain': None, 't2_brain': None}
    with tempfile.TemporaryDirectory() as tmp:
        images = {'t1': str(t1)}
        if t2 is not None:
            ref, img = nib.load(t1), nib.load(t2)
            if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=1e-3):
                raise ValueError(f'{t2} is not on the T1 grid: give the rigid T2 of 1a (<prefix>_T2w_rigid2T1.nii.gz)')
            images['t2'] = str(t2)
        for mod, f in images.items():
            res[f'{mod}_brain'] = str(out_dir / f'{prefix}_{mod.upper()}w_brain_n4.nii.gz')
            _section(f'{mod.upper()}: {N4_REGIONS[n4_region]}')
            n4_then_mask(f, brain_mask, res[f'{mod}_brain'], n4_region, tmp_dir=tmp, name=mod)
    (out_dir / f'{prefix}_T1w_brain_n4.json').write_text(json.dumps(  # record of the ANTs version (n4_is_current)
        {**res, 't1': str(t1), 't2': str(t2) if t2 else None, 'brain_mask': str(brain_mask), 'ants_version': ANTS_VERSION,
         'n4': N4_REGIONS[n4_region], 'n4_region': n4_region, 'antsRegistrationSyN.sh': ants_registration_syn()},
        indent=2))
    return res


def n4_then_mask(image, brain_mask, out, n4_region=N4_REGION_DEFAULT, tmp_dir=None, name='image'):
    """The N4 of part 1c for one image (the T1, or a T2 on the T1 grid) with the brain mask, by n4_region (N4_REGIONS):
    'brain' n4_in_mask, 'head' n4_whole_head_then_mask. Returns out."""
    if n4_region == 'head':
        return n4_whole_head_then_mask(image, brain_mask, out, tmp_dir=tmp_dir, name=name)
    if n4_region == 'brain':
        return n4_in_mask(image, brain_mask, out, tmp_dir=tmp_dir, name=name)
    raise ValueError(f'n4_region must be one of {tuple(N4_REGIONS)}, not {n4_region!r}')


def n4_in_mask(image, brain_mask, out, tmp_dir=None, name='image'):
    """N4 of part 1c inside the brain mask (n4_region 'brain'): ImageMath m with brain_mask (skull stripping),
    TruncateImageIntensity of the voxels in the mask (N4_TRUNCATE, as antsBrainExtraction.sh), N4BiasFieldCorrection
    -x brain_mask (N4_ARGS), ImageMath m again -> out. Returns out."""
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    check_ants_version()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        brain, trunc, n4 = (os.path.join(tmp, f'{name}_{k}.nii.gz') for k in ('brain', 'truncated', 'n4'))
        run_ants('ImageMath', 3, brain, 'm', str(image), str(brain_mask))
        run_ants('ImageMath', 3, trunc, 'TruncateImageIntensity', brain, *N4_TRUNCATE, str(brain_mask))
        run_ants('N4BiasFieldCorrection', '-d', 3, '-i', trunc, '-x', str(brain_mask), *N4_ARGS, '-o', n4)
        run_ants('ImageMath', 3, str(out), 'm', n4, str(brain_mask))
    return str(out)


def n4_whole_head_then_mask(image, brain_mask, out, tmp_dir=None, name='image'):
    """The N4 of part 1c for one image (the T1, or a T2 on the T1 grid), as antsBrainExtraction.sh (N4_TRUNCATE,
    N4_ARGS): ImageMath TruncateImageIntensity, N4BiasFieldCorrection of the whole head (no mask), then ImageMath m with
    brain_mask (skull stripping) -> out. Used by n4correction_and_head2brain and neonorm_eval.brain_to_cerebellum (a
    missing T2 N4). Returns out."""
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    check_ants_version()
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        trunc, head_n4 = os.path.join(tmp, f'{name}_truncated.nii.gz'), os.path.join(tmp, f'{name}_head_n4.nii.gz')
        run_ants('ImageMath', 3, trunc, 'TruncateImageIntensity', str(image), *N4_TRUNCATE)
        run_ants('N4BiasFieldCorrection', '-d', 3, '-i', trunc, *N4_ARGS, '-o', head_n4)
        run_ants('ImageMath', 3, str(out), 'm', head_n4, str(brain_mask))
    return str(out)


def register_to_template(t1_brain, tpl_name, tpl_t1, tpl_mask, out_dir='.', prefix=None, init=None, tpl_head=None):
    """Step 2, the direct normalisation: registration of one scan to one template; once per template of
    normalization_targets().
    t1_brain: bias-corrected, skull-stripped T1 of n4correction_and_head2brain; tpl_t1: skull-stripped template T1 (the
    BCP templates are; MNI: see mni_template); tpl_head: the whole-head template T1, if any (MNI: mni_template()['head']),
    then the fixed image instead of tpl_t1 (since 2026-11-25; tpl_t1 stays the reference of the QC); then
    antsRegistrationSyN.sh -d 3 -f <tpl_head or tpl_t1> -m <t1_brain> -x <tpl_mask> -r 4 -g 0.1 (SYN_ARGS; -t s: rigid +
    affine with MI, SyN with CC radius 4 and gradient step 0.1, the defaults before ANTs 2.6.0; until 2026-11-25 the
    defaults of ANTs 2.6.2, radius 2, step 0.2; more levels when the template has > 256 voxels along an axis, e.g. the
    BCP templates; T1 only; tpl_mask in all stages). The registration starts from
    the alignment of the centres of mass, or from init (-i: a start transform, e.g. of rotation_search_init, for a head
    that lies rotated in the field of view).
    Saved in out_dir:
      <prefix>_to-<tpl_name>_0GenericAffine.mat, _1Warp.nii.gz   subject -> template: transforms [warp, affine]
      <prefix>_to-<tpl_name>_1InverseWarp.nii.gz                  template -> subject: transforms [affine, inverse warp],
                                                                  whichtoinvert [True, False]
      <prefix>_to-<tpl_name>_Warped.nii.gz                        t1_brain in template space (linear interpolation)
    Returns a dict of the outputs, the template files (with md5) and the antsRegistration call it made ('ants_call').
    QC: direct_norm_qc / registration_qc."""
    script = ants_registration_syn()
    if not script:
        raise RuntimeError('antsRegistrationSyN.sh not found: set ANTSPATH to the ANTs bin folder (see README.md)')
    check_ants_version()
    prefix = prefix or default_prefix(t1_brain)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    res = {'template': tpl_name, 't1_brain': str(t1_brain), 'tpl_t1': str(tpl_t1), 'tpl_t1_md5': _md5(tpl_t1),
           'tpl_mask': str(tpl_mask), 'tpl_mask_md5': _md5(tpl_mask), 'registration': REGISTRATION,
           'fixed': str(tpl_head or tpl_t1), 'fixed_md5': _md5(tpl_head or tpl_t1), 'settings': SETTINGS,
           'ants_version': ants_version(), 'init': str(init) if init else None}
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, 'reg_')
        cmd = [script, '-d', '3', '-f', str(tpl_head or tpl_t1), '-m', str(t1_brain), '-x', str(tpl_mask), '-o', out] + \
              SYN_ARGS + (['-n', str(n_threads())] if n_threads() else []) + (['-i', str(init)] if init else [])
        _section(f'registration to {tpl_name} (antsRegistrationSyN.sh)')
        lines = _run(cmd, env=_ants_env()).splitlines()
        i = next((k for k, line in enumerate(lines) if 'antsRegistration call:' in line), None)
        res['ants_call'] = ' '.join(lines[i + 2].split()) if i is not None and len(lines) > i + 2 else None
        for key, suffix in (('affine', '0GenericAffine.mat'), ('warp', '1Warp.nii.gz'),
                            ('inverse_warp', '1InverseWarp.nii.gz'), ('warped', 'Warped.nii.gz')):
            res[key] = str(out_dir / f'{prefix}_to-{tpl_name}_{suffix}')
            shutil.copy(out + suffix, res[key])
    return res


def rotation_search_init(t1_brain, tpl_t1, out_mat, spacing=4, search_degrees=30):
    """Start transform of register_to_template (init) for a head that lies rotated in the field of view, which the
    alignment of the centres of mass of antsRegistrationSyN.sh does not correct: antsAI, rigid, Mattes MI, all rotations
    in steps of search_degrees about each axis, of the skull-stripped T1 on the skull-stripped template, both resampled
    to `spacing` mm for speed. Writes out_mat (ITK, template = fixed) and returns its path."""
    with tempfile.TemporaryDirectory() as tmp:
        fixed, moving = os.path.join(tmp, 'fixed.nii.gz'), os.path.join(tmp, 'moving.nii.gz')
        run_ants('ResampleImageBySpacing', 3, tpl_t1, fixed, spacing, spacing, spacing, 0)
        run_ants('ResampleImageBySpacing', 3, t1_brain, moving, spacing, spacing, spacing, 0)
        _section(f'rotation search (antsAI, {search_degrees} degree steps, {spacing} mm)')
        run_ants('antsAI', '-d', 3, '-m', f'Mattes[{fixed},{moving},32,Regular,0.25]', '-t', 'Rigid[0.1]',
                 '-s', f'[{search_degrees},1]', '-c', 10, '-o', out_mat, '-v', 1)
    return str(out_mat)


def rotation_start(init, t1_brain, tpl_t1, out_mat):
    """Start transform of register_to_template for tpl_t1 with the rotation of another start transform (init: of
    rotation_search_init against the BCP template, whose axes are those of MNI) and the centres of mass of tpl_t1 and
    t1_brain aligned. For MNI: a rotation search against MNI itself picked a wrong rotation in infants below about 11
    months (adult vs infant contrast; notebook 3, A.3.1.1: principal axes of the moved brain mask 31-57 degrees off MNI,
    4-12 degrees with this start). Writes out_mat (ITK, template = fixed) and returns its path."""
    import ants
    tr = ants.read_transform(str(init))
    rot = np.column_stack([tr.apply_to_vector(list(e)) for e in np.eye(3)])  # rotation part of init
    c_fix = np.array(ants.get_center_of_mass(ants.image_read(str(tpl_t1))))
    c_mov = np.array(ants.get_center_of_mass(ants.image_read(str(t1_brain))))
    start = ants.create_ants_transform('AffineTransform', precision='double', dimension=3, matrix=rot,
                                       center=list(c_fix), translation=list(c_mov - c_fix))
    ants.write_transform(start, str(out_mat))
    return str(out_mat)


# ---------------------------------------------------------------------------
# One scan: step 1 (preprocess) and step 2 (direct_normalize)
# ---------------------------------------------------------------------------

PREPROCESS_STEPS = ('orient', 'brain_mask', 'n4')  # parts 1a, 1b, 1c of step 1 (preprocess, redo_from)


def preprocess_outputs(out_dir, prefix, t1=None, t2=None):
    """Per part of step 1 (PREPROCESS_STEPS): True if its output exists. orient: the scan's rigid T2
    (existing_rigid_t2; True without a T2: the reoriented images are temporary); brain_mask:
    <prefix>_T1w_brain_mask.nii.gz; n4: <prefix>_T1w_brain_n4.nii.gz and its record json (and, with a T2,
    <prefix>_T2w_brain_n4.nii.gz)."""
    d = Path(out_dir)
    n4 = [d / f'{prefix}_T1w_brain_n4.nii.gz', d / f'{prefix}_T1w_brain_n4.json'] + \
         ([d / f'{prefix}_T2w_brain_n4.nii.gz'] if t2 else [])
    return {'orient': t2 is None or existing_rigid_t2(d, prefix, t1, t2) is not None,
            'brain_mask': (d / f'{prefix}_T1w_brain_mask.nii.gz').exists(),
            'n4': all(f.exists() for f in n4)}


def direct_normalize(t1_brain, age_months, out_dir=None, prefix=None, brain_mask=None, t2=None, templates=None,
                     rotation_init=True, bcp_dir=None, mni_dir=None):
    """Direct normalisation of one scan (step 2 of the pipeline; until 2026-11-12 also the skull stripping + N4,
    now 1c): the N4 T1 of step 1 registered to each template itself. Its QC is
    direct_norm_qc(<prefix>_direct_normalize.json), run apart.
    register_to_template for every template of `templates` (names; default normalization_targets(age_months):
         the BCP template of the nearest atlas month and MNI; e.g. the other templates of the scan's avgsubj edges,
         avgsubj_edges) -> transforms and warped T1; templates registered before and not in `templates` are kept;
         with rotation_init (default), every registration starts from the rotation of rotation_search_init against
         the BCP template of the age (bcp_template; its init.mat is reused if that template is not registered again),
         for the other templates with the centres of mass aligned (rotation_start), so that a head that lies rotated
         in the field of view is registered too (why for every scan: notebook 3, A.3.1.1); <prefix>_direct_to-<template>
         _init.mat, a record only: it is inside 0GenericAffine.mat. A rotation search against MNI itself picked a
         wrong rotation below about 11 months (adult vs infant contrast). rotation_init=False: the centre-of-mass
         start of antsRegistrationSyN.sh.
    The registrations use the T1 only (for now; a T1 + T2 normalisation may follow).
    t1_brain: <prefix>_T1w_brain_n4.nii.gz of step 1 (skull-stripped, bias-corrected); out_dir: default the folder of
    t1_brain; prefix: default from the name of t1_brain. brain_mask, t2 (the rigid T2): not used here, recorded for the
    QC and step 3; default from <prefix>_preprocess.json of out_dir, else from an existing <prefix>_direct_normalize.json
    (registrations of before 2026-11-12). Writes <prefix>_direct_normalize.json (an existing file is updated:
    inputs, software, 'head2brain' (the N4 images, as before 2026-11-12), per template the files and the
    antsRegistration calls) and returns its content."""
    t1_brain = Path(t1_brain)
    if not t1_brain.exists():
        raise FileNotFoundError(f'{t1_brain} missing: run step 1 (preprocess) first')
    prefix = prefix or t1_brain.name.replace('_T1w_brain_n4.nii.gz', '')
    out_dir = Path(out_dir) if out_dir else t1_brain.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / f'{prefix}_direct_normalize.json'
    log = json.loads(log_file.read_text()) if log_file.exists() else {}
    prep_file = out_dir / f'{prefix}_preprocess.json'
    prep = json.loads(prep_file.read_text()) if prep_file.exists() else {}
    old = log.get('inputs', {})
    log['inputs'] = {**old, 't1_brain': str(t1_brain), 'age_months': float(age_months), 'prefix': prefix,
                     'brain_mask': str(brain_mask or prep.get('skull_strip', {}).get('brain_mask') or old.get('brain_mask')),
                     't2': str(t2 or prep.get('orient', {}).get('t2_on_t1') or old.get('t2') or '') or None,
                     'preprocess_json': str(prep_file) if prep else old.get('preprocess_json')}
    log['head2brain'] = {**(prep.get('head2brain') or log.get('head2brain') or {}), 't1_brain': str(t1_brain)}
    log['software'] = environment_info()
    targets = ([template_by_name(n, bcp_dir, mni_dir) for n in templates] if templates
               else normalization_targets(age_months, bcp_dir, mni_dir))
    if rotation_init:
        bcp = bcp_template(age_months, bcp_dir)
        bcp_mat = out_dir / f"{prefix}_direct_to-{bcp['name']}_init.mat"
        bcp_init = str(bcp_mat) if bcp_mat.exists() and bcp['name'] not in [t['name'] for t in targets] \
            else rotation_search_init(t1_brain, bcp['t1'], bcp_mat)
    log.setdefault('normalize', {})
    for tpl in targets:
        init = None
        if rotation_init:
            init = bcp_init if tpl['name'] == bcp['name'] else \
                rotation_start(bcp_init, t1_brain, tpl['t1'], out_dir / f"{prefix}_direct_to-{tpl['name']}_init.mat")
        reg = register_to_template(t1_brain, tpl['name'], tpl['t1'], tpl['mask'], out_dir, f'{prefix}_direct', init=init,
                                   tpl_head=tpl.get('head'))
        log['normalize'][tpl['name']] = {**reg, 'tpl_cerebellum': tpl['cerebellum']}
    log_file.write_text(json.dumps(log, indent=2, default=str))
    return log


def _job_script(job, name, log_dir, commands, setup, cpus, mem, time):
    """Write <log_dir>/<name>.sh: Slurm settings (job name `job`, the short name squeue shows; output
    <log_dir>/<name>.out), setup, ANTSPATH / NEONORM_* of this Python session, commands. Not the CPU threads of this
    session (NEONORM_NTHREADS, e.g. of a notebook; also unset, as sbatch passes the environment on): a job uses the CPUs
    it asks for (SLURM_CPUS_PER_TASK, n_threads). It runs with sbatch (one job) or with bash inside a task of a job array
    (submit_direct_normalize_array). A new script replaces the old one. Returns its path."""
    log_dir.mkdir(parents=True, exist_ok=True)
    exports = [f'export {k}={shlex.quote(os.environ[k])}' for k in
               ('ANTSPATH', 'NEONORM_SYNTHSTRIP_MODELS', 'NEONORM_BCP_TEMPLATES', 'NEONORM_MNI_TEMPLATE')
               if os.environ.get(k)] + ['unset NEONORM_NTHREADS']
    script = '\n'.join(['#!/bin/bash', f'#SBATCH --job-name={job}', f'#SBATCH --cpus-per-task={cpus}',
                        f'#SBATCH --mem={mem}', f'#SBATCH --time={time}', f'#SBATCH --output={log_dir}/{name}.out',
                        setup, *exports, 'set -e', *[' '.join(shlex.quote(str(c)) for c in cmd) for cmd in commands]]) + '\n'
    sh = log_dir / f'{name}.sh'
    sh.write_text(script)
    return sh


SBATCH_WAIT = 60  # seconds between two tries of a job refused for the limit of submitted jobs


def _sbatch(script, *options):
    """sbatch --parsable <options> <script>; returns the job id. More jobs than may run at once (MaxJobs, the CPU limit)
    are accepted and wait in the queue; only the limit of submitted jobs (MaxSubmitJobs, e.g. 2000 per user, array tasks
    included) makes sbatch refuse a job: then it waits SBATCH_WAIT seconds and tries again, until it is accepted (a
    loop over a dataset then waits here)."""
    told = False
    while True:
        r = subprocess.run(['sbatch', '--parsable', *options, str(script)], capture_output=True, text=True)
        if not r.returncode:
            return r.stdout.strip().split(';')[0]
        if 'MaxSubmit' not in r.stderr:
            raise RuntimeError(f'sbatch failed: {r.stderr.strip()}')
        if not told:
            print(f'Slurm: the limit of submitted jobs is reached ({r.stderr.strip()}); waiting until jobs finish '
                  f'(a try every {SBATCH_WAIT} s)', flush=True)
            told = True
        import time
        time.sleep(SBATCH_WAIT)


NORM_JOB = {'cpus': 8, 'mem': '16G', 'time': '04:00:00'}  # Slurm resources of step 2 (registrations)
# step 1 and then step 2 in one job (direct_normalize_job_scripts with preprocess): SynthStrip needs 24G; up to 5 templates
DIRECT_STEP1_JOB = {'cpus': 8, 'mem': '24G', 'time': '10:00:00'}


def direct_normalize_job_scripts(t1_brain, age_months, out_dir=None, prefix=None, brain_mask=None, t2=None, setup='',
                                 rotation_init=True, templates=None, preprocess=None):
    """Write, without submitting, the Slurm job script of direct_normalize() of one scan: <out_dir>/log/
    <prefix>_direct_normalize.sh (job <number>_direct, NORM_JOB; output <prefix>_direct_normalize.out; with
    `templates`: <prefix>_direct_normalize_to-<template>[-<template>].sh / .out, so earlier logs are kept); it runs
    `python neonorm.py --direct_normalize <t1_brain> ...` (and --brain_mask, --t2, --no_rotation_init, --templates).
    <number>: the prefix without 'sub-'. Arguments as direct_normalize. preprocess (optional): a dict of the arguments
    of preprocess (t1; optional t2, brain_mask, redo_from, n4_region): step 1 first in the same job (as pipeline: no
    waiting between the steps; with redo_from None it runs only the parts whose outputs are missing), resources
    DIRECT_STEP1_JOB. Used by submit_direct_normalize (one scan),
    submit_direct_normalize_array (many scans) and neonorm_eval.submit_direct_normalize_qc_array (with the QC after
    it). Returns {'prefix', 'age_months', 't1_brain', 'templates', 'rotation_init', 'out_dir', 'script', 'log'}."""
    t1_brain = Path(t1_brain)
    prefix = prefix or t1_brain.name.replace('_T1w_brain_n4.nii.gz', '')
    names = list(templates) if templates else [tpl['name'] for tpl in normalization_targets(age_months)]
    for name in names:
        template_by_name(name)  # fails here if a template file is missing
    out_dir = Path(out_dir) if out_dir else t1_brain.parent
    log_dir = out_dir / 'log'
    cmd = ['python', Path(__file__).resolve(), '--direct_normalize', t1_brain, age_months, out_dir, '--prefix', prefix] + \
          (['--brain_mask', brain_mask] if brain_mask else []) + (['--t2', t2] if t2 else []) + \
          ([] if rotation_init else ['--no_rotation_init']) + (['--templates', *names] if templates else [])
    cmds = [_preprocess_cmd(age_months=age_months, out_dir=out_dir, prefix=prefix, **preprocess), cmd] if preprocess else [cmd]
    name = f'{prefix}_direct_normalize' + (f"_to-{'-'.join(names)}" if templates else '')
    script = _job_script(f"{prefix.replace('sub-', '')}_direct", name, log_dir, cmds, setup,
                         **(DIRECT_STEP1_JOB if preprocess else NORM_JOB))
    return {'prefix': prefix, 'age_months': float(age_months), 't1_brain': str(t1_brain), 'templates': names,
            'rotation_init': bool(rotation_init), 'out_dir': str(out_dir), 'script': str(script),
            'log': str(log_dir / f'{name}.out')}


def submit_direct_normalize(t1_brain, age_months, out_dir=None, prefix=None, brain_mask=None, t2=None, setup='',
                            rotation_init=True, templates=None):
    """direct_normalize() of one scan as a Slurm job (job <number>_direct); computes nothing itself. Writes the job
    script (direct_normalize_job_scripts) and submits it. setup: shell lines that prepare the Python environment on
    your cluster (module load / conda activate). Returns the dict of direct_normalize_job_scripts with 'job_id'. For
    many scans: submit_direct_normalize_array; with the QC after it: neonorm_eval.submit_direct_normalize_qc_array."""
    res = direct_normalize_job_scripts(t1_brain, age_months, out_dir, prefix, brain_mask, t2, setup, rotation_init,
                                       templates)
    res['job_id'] = _sbatch(res['script'])
    return res


def submit_direct_normalize_array(scans, run_dir, setup='', max_running=50, use_slurm=True, local_parallel=1):
    """direct_normalize() of many scans as one Slurm job array `direct` (one task per scan, NORM_JOB), so that all
    waiting happens in the Slurm queue; at most max_running tasks at the same time. scans: one dict per scan with the
    arguments of direct_normalize_job_scripts (t1_brain, age_months; optional out_dir, prefix, brain_mask, t2,
    rotation_init, templates). Each task runs the job script of its scan with bash (<out_dir>/log/
    <prefix>_direct_normalize.sh / .out). run_dir gets the task list (direct_tasks.tsv: script and output, line i =
    task i), the array script and the Slurm output per task (direct_<job id>_<task>.out: only messages of Slurm itself,
    e.g. a memory or time limit). Slurm limits: at most MaxArraySize - 1 tasks per array, and every task counts for
    MaxSubmitJobs (sacctmgr show assoc). With the QC after each task: neonorm_eval.submit_direct_normalize_qc_array.
    Returns {'job_id', 'run_dir', 'visits': the dicts of direct_normalize_job_scripts, each with 'task' (array
    index)}. use_slurm: True (default) Slurm jobs (up to max_running runs single jobs, more one job array); False (no Slurm, e.g. a Mac): the job scripts run with bash on this computer, in the background, local_parallel at a time (_submit_array)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scans = [{**direct_normalize_job_scripts(**v, setup=setup), 'task': i} for i, v in enumerate(scans, 1)]
    job_id = _submit_array([(v['script'], v['log']) for v in scans], run_dir, 'direct', NORM_JOB, max_running, use_slurm=use_slurm,
                           local_parallel=local_parallel)
    return {'job_id': job_id, 'run_dir': str(run_dir), 'visits': scans}


def _submit_array(tasks, run_dir, array, job, max_running, after=(), use_slurm=True, after_each=None,
                  local_parallel=1):
    """The job scripts of tasks ((script, output) per task) as one array `array`. Writes <run_dir>/<array>_tasks.tsv
    (script and output, line i = task i). use_slurm True (default; sbatch must be on the PATH): more tasks than
    max_running: one Slurm job array (resources `job`; at most max_running tasks at the same time; `after`: sbatch
    options, e.g. a dependency), <array>_array.sh and the Slurm output per task (<array>_<job id>_<task>.out), returns
    the job id; up to max_running tasks: one Slurm job per job script (job name `array`, the resources and the output
    of the script itself; `after` and after_each[i]: sbatch options of job i), returns their ids joined by ','. use_slurm False (no Slurm, e.g. a Mac):
    <array>_bash.sh runs the job scripts with bash on this computer, in the background, local_parallel at a time
    (default 1: every run uses all CPU threads; `after`, max_running unused), its output <array>_bash.out (a
    line per script started); returns 'local-<pid>'."""
    tasks_file = run_dir / f'{array}_tasks.tsv'
    tasks_file.write_text(''.join(f'{script}\t{log}\n' for script, log in tasks))
    if not use_slurm:
        sh = run_dir / f'{array}_bash.sh'
        sh.write_text('\n'.join([
            '#!/bin/bash', f'# {array}: the job scripts of {tasks_file.name} with bash, {local_parallel} at a time (no Slurm)',
            'n=0', 'while IFS=$\'\\t\' read -r script out; do', '    echo "$(date +%T) $script"',
            '    bash "$script" > "$out" 2>&1 &', '    n=$((n + 1))',
            f'    if [ "$n" -ge {local_parallel} ]; then wait; n=0; fi', f'done < {shlex.quote(str(tasks_file))}', 'wait',
            'echo "$(date +%T) done"']) + '\n')
        with open(run_dir / f'{array}_bash.out', 'w') as out:
            p = subprocess.Popen(['bash', str(sh)], stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        return f'local-{p.pid}'
    if not shutil.which('sbatch'):
        raise RuntimeError('sbatch not found: no Slurm on this computer, use use_slurm=False')
    if len(tasks) <= max_running:  # few tasks: one job each (an array only helps when tasks wait for max_running)
        return ','.join(_sbatch(script, f'--job-name={array}', *after, *([after_each[i]] if after_each else []))
                        for i, (script, _) in enumerate(tasks))
    sh = run_dir / f'{array}_array.sh'
    sh.write_text('\n'.join([
        '#!/bin/bash', f'#SBATCH --job-name={array}', f'#SBATCH --array=1-{len(tasks)}%{max_running}',
        f'#SBATCH --cpus-per-task={job["cpus"]}', f'#SBATCH --mem={job["mem"]}', f'#SBATCH --time={job["time"]}',
        f'#SBATCH --output={run_dir}/{array}_%A_%a.out',
        f'IFS=$\'\\t\' read -r script out < <(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(str(tasks_file))})',
        'bash "$script" > "$out" 2>&1']) + '\n')
    return _sbatch(sh, *after)


PREPROCESS_JOB = {'cpus': 2, 'mem': '24G', 'time': '01:00:00'}  # Slurm resources of step 1 (SynthStrip, N4)


def preprocess_job_script(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, setup='', redo_from=None,
                          n4_region=N4_REGION_DEFAULT):
    """Write, without submitting, the Slurm job script of step 1 (preprocess) of one run: <out_dir>/log/
    <prefix>_preprocess.sh (job <number>_prep, PREPROCESS_JOB; output <prefix>_preprocess.out); it runs `python
    neonorm.py --preprocess <t1> <age_months> <out_dir> --prefix <prefix> --n4_region <n4_region>` (and --t2,
    --brain_mask, --redo_from). Arguments as preprocess.
    Returns {'prefix', 'age_months', 't1', 't2', 'brain_mask', 'redo_from', 'n4_region', 'out_dir', 'script', 'log'}."""
    prefix = prefix or default_prefix(t1)
    out_dir, log_dir = Path(out_dir), Path(out_dir) / 'log'
    cmd = _preprocess_cmd(t1, age_months, out_dir, t2, prefix, brain_mask, redo_from, n4_region)
    script = _job_script(f"{prefix.replace('sub-', '')}_prep", f'{prefix}_preprocess', log_dir, [cmd], setup,
                         **PREPROCESS_JOB)
    return {'prefix': prefix, 'age_months': float(age_months), 't1': str(t1), 't2': str(t2) if t2 else None,
            'brain_mask': str(brain_mask) if brain_mask else None, 'redo_from': redo_from, 'n4_region': n4_region,
            'out_dir': str(out_dir),
            'script': str(script),
            'log': str(log_dir / f'{prefix}_preprocess.out')}


def _preprocess_cmd(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None,
                    n4_region=N4_REGION_DEFAULT):
    """The command line of step 1 of one run (preprocess_job_script; direct_normalize_job_scripts with preprocess)."""
    return ['python', Path(__file__).resolve(), '--preprocess', t1, age_months, out_dir, '--prefix',
            prefix or default_prefix(t1), '--n4_region', n4_region] + (['--t2', t2] if t2 else []) + \
           (['--brain_mask', brain_mask] if brain_mask else []) + (['--redo_from', redo_from] if redo_from else [])


def submit_preprocess_array(runs, run_dir, setup='', max_running=50, use_slurm=True, local_parallel=1):
    """Step 1 (preprocess) of many runs as one Slurm job array `prep` (one task per run, PREPROCESS_JOB), at most
    max_running tasks at the same time. runs: one dict per run with the arguments of preprocess (t1, age_months,
    out_dir; optional t2, prefix, brain_mask: an own mask, with a prefix of its own, e.g. <id>_manual_mask; redo_from).
    Per run
    the job script and its full output in <out_dir>/log/ (preprocess_job_script); run_dir: the task list, the array
    script and Slurm's own messages (_submit_array). setup: shell lines that prepare the Python environment (e.g.
    `source <software folder>/neonorm_env.sh`). Returns {'job_id', 'run_dir', 'runs': the dicts of
    preprocess_job_script, each with 'task' (array index)}. use_slurm: True (default) Slurm jobs (up to max_running runs single jobs, more one job array); False (no Slurm, e.g. a Mac): the job scripts run with bash on this computer, in the background, local_parallel at a time (_submit_array)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    runs = [{**preprocess_job_script(**r, setup=setup), 'task': i} for i, r in enumerate(runs, 1)]
    job_id = _submit_array([(r['script'], r['log']) for r in runs], run_dir, 'prep', PREPROCESS_JOB, max_running, use_slurm=use_slurm,
                           local_parallel=local_parallel)
    return {'job_id': job_id, 'run_dir': str(run_dir), 'runs': runs}


# ---------------------------------------------------------------------------
# Indirect normalisation (notebook 4, evaluation phase): scan -> BCP template -> ... -> MNI
# File names (way = direct / tpl2tpl / avgsubj): edge (one step) <mov>_<way>_to-<fix>_*; scan along a path
# <id>_<way>-<path>_to-<target>_*, <path> = all BCP months passed, start first, joined by '-' (e.g. 00-06; no shorthand)
# ---------------------------------------------------------------------------

def template_by_name(name, bcp_dir=None, mni_dir=None):
    """Template dict (as bcp_template / mni_template) of a name: 'BCP03M' or MNI_NAME."""
    return mni_template(mni_dir) if name == MNI_NAME else bcp_template(int(name[3:-1]), bcp_dir)


def adjacent_chain():
    """Template names from the youngest BCP template to MNI in steps of one atlas month:
    ['BCP00M', 'BCP01M', ..., 'BCP60M', 'MNI152NLin2009cSym']."""
    return [f'BCP{m:02d}M' for m in BCP_MONTHS] + [MNI_NAME]


def chain_transforms(path, xfm_dir):
    """Transforms (antsApplyTransforms / ants.apply_transforms order, the last applied first) that move an image of
    template path[0] along the templates of `path` to path[-1] with the tpl2tpl registrations in xfm_dir; one
    interpolation however many steps. E.g. ['BCP03M', 'BCP04M', 'MNI152NLin2009cSym']."""
    tx = []
    for a, b in zip(path[:-1], path[1:]):
        edge = Path(xfm_dir) / f'{a}_tpl2tpl_to-{b}'
        tx = [f'{edge}_1Warp.nii.gz', f'{edge}_0GenericAffine.mat'] + tx
    return tx


def avgsubj_scan_transforms(normalize_json, a, b):
    """Transforms (antsApplyTransforms order, the last applied first) and whichtoinvert that move an image of template
    a through a scan to template b with the direct registrations of the scan (normalize_json:
    <prefix>_direct_normalize.json, registered to a and to b): template a -> scan [a: 0GenericAffine inverted,
    1InverseWarp], then scan -> template b [b: 1Warp, 0GenericAffine]; no init.mat (it is in 0GenericAffine.mat)."""
    reg = json.loads(Path(normalize_json).read_text())['normalize']
    return [reg[b]['warp'], reg[b]['affine'], reg[a]['affine'], reg[a]['inverse_warp']], [False, False, True, False]


def _avgsubj_scan_field(normalize_json, a, b, ref, field):
    """Composite field template a -> scan -> template b (avgsubj_scan_transforms) on the grid of ref, written to
    field (antsApplyTransforms -o [field,1]); returns the nibabel image and its data (float64)."""
    tx, inv = avgsubj_scan_transforms(normalize_json, a, b)
    run_ants('antsApplyTransforms', '-d', 3, '-r', ref, '-o', f'[{field},1]',
             *[x for t, n in zip(tx, inv) for x in ('-t', f'[{t},1]' if n else t)])
    img = nib.load(field)
    return img, np.asarray(img.dataobj, dtype=np.float64)


def path_months(path):
    """The <path> of the scan file names: ['BCP00M', 'BCP01M', 'BCP02M'] -> '00-01-02'."""
    return '-'.join(name[3:-1] for name in path)


def avgsubj_field_without(a, b, child, out, xfm_dir):
    """The avgsubj field of edge a -> b (<xfm_dir>/<a>_avgsubj_to-<b>.json) without the scans of `child` (way
    avgsubjl1o of scan_to_mni): the saved average if child is None or has no scan in the edge, else (sum - their fields) / (n - their number), the fields made again (avgsubj_scan_transforms),
    written to `out` (float32). Returns {'edge', 'field', 'n_visits' (in the field), 'left_out' (scans of the
    child)}. The average and the sum are the files next to the json (<a>_avgsubj_to-<b>_Warp.nii.gz, _sum.nii.gz),
    not the paths in it, so the template steps can be in any folder (e.g. the release of setup_neonorm.sh)."""
    root = Path(xfm_dir)
    e = json.loads((root / f'{a}_avgsubj_to-{b}.json').read_text())
    own = [v for v in e['visits'] if v.get('child') == child] if child is not None else []  # None: the average
    res = {'edge': f'{a} -> {b}', 'field': str(root / f'{a}_avgsubj_to-{b}_Warp.nii.gz'), 'n_visits': e['n_visits'],
           'left_out': len(own)}
    if not own:
        return res
    if len(own) == e['n_visits']:
        raise ValueError(f'{a} -> {b}: all scans are of child {child}')
    img = nib.load(root / f'{a}_avgsubj_to-{b}_sum.nii.gz')
    total = np.asarray(img.dataobj, dtype=np.float64)
    with tempfile.TemporaryDirectory() as tmp:
        for v in own:
            _section(f'{a} -> {b}: average without {Path(v["normalize_json"]).parent.name}')
            total -= _avgsubj_scan_field(v['normalize_json'], a, b, e['tpl_t1'], os.path.join(tmp, 'field.nii'))[1]
    nib.save(nib.Nifti1Image((total / (e['n_visits'] - len(own))).astype(np.float32), img.affine, img.header), out)
    return {**res, 'field': str(out), 'n_visits': e['n_visits'] - len(own)}


SCAN_WAYS = ('direct', 'tpl2tpl', 'avgsubj', 'avgsubjl1o')  # ways of scan_to_mni


def scan_to_mni(normalize_json, way, path=(), child=None, xfm_root=None, mni_dir=None, extra=None):
    """The part of step 2 after the registration (normalize_4d): one scan to MNI by one way (SCAN_WAYS): 'direct' (its
    MNI registration, no path), or along `path` (BCP template names from the start template, then MNI) scan ->
    path[0] (its registration) + per step: 'avgsubj' the average of the scans of the step
    (<a>_avgsubj_to-<b>_Warp.nii.gz), 'tpl2tpl' the template registration (chain_transforms), 'avgsubjl1o' the
    average without the scans of the scan's `child` (avgsubj_field_without, leave one child out). All transforms are
    composed into one field on the MNI grid (antsApplyTransforms -o [field,1]; not kept), which moves, with one
    interpolation, the skull-stripped, bias-corrected T1 of the scan (t1_brain of normalize_json, linear); the log
    Jacobian determinant of the field (CreateJacobianDeterminantImage ... 1 1, geometric since 2026-11-25; MNI brain
    mask, 0 outside) is the local volume change. extra: more images of the scan moved with the same field, {key:
    (image or None, file suffix, interpolation, ANTs pixel type)} (neonorm_eval.scan_to_mni_eval: the brain mask and
    the reference cerebellum); None: that file None. The values at MNI (T1 r, overlap, log Jacobian):
    neonorm_eval.mni_metrics, written by neonorm_eval.scan_to_mni_eval. Saved next to normalize_json, <stem> =
    <prefix>_<way>[-<months of the path>]_to-MNI152NLin2009cSym (e.g. sub-01_avgsubj-01-02-03-04-05-06_to-..., or
    sub-02_direct_to-...): <stem>_T1w.nii.gz (float32), <stem>_logjd.nii.gz (float32), the extra images and
    <stem>.json (way, path, n_steps, start_month, child, edges, transforms, the ANTs command lines in the order run
    and the steps in Python ('<tmp>': the temporary folder, deleted), inputs, files, software), whose
    content it returns."""
    global ANTS_COMMANDS
    check_ants_version()
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    nj = Path(normalize_json)
    norm = json.loads(nj.read_text())
    prefix, path, mni, extra = norm['inputs']['prefix'], list(path), mni_template(mni_dir), dict(extra or {})
    if (way not in SCAN_WAYS or (way == 'direct') == bool(path) or (path and xfm_root is None)
            or (way == 'avgsubjl1o' and child is None)):
        raise ValueError(f'{way}, path {path}: direct takes no path, the others a path and xfm_root, avgsubjl1o a child')
    stem = nj.parent / (f'{prefix}_{way}' + (f'-{path_months(path)}' if path else '') + f'_to-{MNI_NAME}')
    steps = list(zip(path, path[1:] + [MNI_NAME]))
    reg = norm['normalize'][path[0] if path else MNI_NAME]
    files = {'t1': f'{stem}_T1w.nii.gz', 'logjd': f'{stem}_logjd.nii.gz'} | \
            {k: (f'{stem}_{suffix}' if image else None) for k, (image, suffix, _, _) in extra.items()}
    res = {'way': way, 'prefix': prefix, 'normalize_json': str(nj), 'path': path, 'n_steps': len(path), 'settings': SETTINGS,
           'start_month': int(path[0][3:-1]) if path else None, 'target': MNI_NAME, 'child': child,
           'edges': [{'edge': f'{a} -> {b}'} for a, b in steps]}
    python_steps = []
    ANTS_COMMANDS = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if way == 'tpl2tpl':
                tx = chain_transforms(path + [MNI_NAME], Path(xfm_root) / 'tpl2tpl')
            elif way in ('avgsubj', 'avgsubjl1o'):
                res['edges'] = [avgsubj_field_without(a, b, child if way == 'avgsubjl1o' else None,
                                                      os.path.join(tmp, f'{a}_to-{b}.nii'), Path(xfm_root) / 'avgsubj')
                                for a, b in steps]
                tx = [e['field'] for e in reversed(res['edges'])]
                python_steps += [f"{e['edge']}: <tmp>/{Path(e['field']).name} = (sum - the {e['left_out']} fields of the "
                                 f"child) / {e['n_visits']}" for e in res['edges'] if e['left_out']]
            else:
                tx = []
            tx += [reg['warp'], reg['affine']]
            field = os.path.join(tmp, 'field.nii')
            _section(f'{prefix}: {way} {path_months(path)} to MNI, {len(tx)} transforms composed')
            run_ants('antsApplyTransforms', '-d', 3, '-r', mni['t1'], '-o', f'[{field},1]', *[x for t in tx for x in ('-t', t)])
            run_ants('antsApplyTransforms', '-d', 3, '-i', norm['head2brain']['t1_brain'], '-r', mni['t1'], '-o',
                     files['t1'], '-n', 'Linear', '-u', 'float', '-t', field)
            for k, (image, _, interpolation, pixel) in extra.items():
                if image:
                    run_ants('antsApplyTransforms', '-d', 3, '-i', image, '-r', mni['t1'], '-o', files[k], '-n',
                             interpolation, '-u', pixel, '-t', field)
            logjd = os.path.join(tmp, 'logjd.nii')
            run_ants('CreateJacobianDeterminantImage', 3, field, logjd, *JACOBIAN_ARGS)
            mask = nib.load(mni['mask'])
            jd = np.squeeze(np.asarray(nib.load(logjd).dataobj, dtype=np.float32)) * (np.asarray(mask.dataobj) > 0)
            nib.save(nib.Nifti1Image(jd.astype(np.float32), mask.affine), files['logjd'])
            python_steps.append(f"{files['logjd']} = <tmp>/logjd.nii x ({mni['mask']} > 0), float32")
            hide = lambda s: s.replace(tmp, '<tmp>')
            res.update(transforms=[hide(t) for t in tx], commands=[hide(c) for c in ANTS_COMMANDS],
                       python_steps=python_steps)
            for e in res['edges']:
                if 'field' in e:
                    e['field'] = hide(e['field'])
    finally:
        ANTS_COMMANDS = None
    res.update(inputs={'t1_brain': norm['head2brain']['t1_brain']} | {k: (str(v[0]) if v[0] else None) for k, v in extra.items()},
               files=files, software=environment_info())
    Path(f'{stem}.json').write_text(json.dumps(res, indent=2, default=str))
    return res


# ---------------------------------------------------------------------------
# Step 2 in one function: normalize_4d (direct_normalize, then scan_to_mni, by age)
# ---------------------------------------------------------------------------


def normalize_4d_job_script(t1_brain, age_months, out_dir=None, prefix=None, start_tpl=None, end_tpl=MNI_NAME, keep_inverse=True,
                            setup='', xfm_root=None, rotation_init=True):
    """Write, without submitting, the Slurm job script of normalize_4d of one scan: <out_dir>/log/
    <prefix>_normalize_4d.sh (job <number>_norm4d, NORM_JOB; output <prefix>_normalize_4d.out); it runs `python
    neonorm.py --normalize_4d <t1_brain> <age_months> <out_dir> --prefix <prefix>` (and --start_tpl, --end_tpl, --no_inverse,
    --no_rotation_init). Arguments as normalize_4d. Returns {'prefix', 'age_months', 't1_brain', 'start_tpl', 'end_tpl',
    'rotation_init', 'script', 'log'}."""
    t1_brain = Path(t1_brain)
    prefix = prefix or t1_brain.name.replace('_T1w_brain_n4.nii.gz', '')
    out_dir = Path(out_dir) if out_dir else t1_brain.parent
    cmd = ['python', Path(__file__).resolve(), '--normalize_4d', t1_brain, age_months, out_dir, '--prefix', prefix] + \
          (['--start_tpl', start_tpl] if start_tpl else []) + (['--end_tpl', end_tpl] if end_tpl != MNI_NAME else []) + ([] if keep_inverse else ['--no_inverse']) + \
          (['--xfm_root', xfm_root] if xfm_root else []) + ([] if rotation_init else ['--no_rotation_init'])
    sh = _job_script(f"{prefix.replace('sub-', '')}_norm4d", f'{prefix}_normalize_4d', out_dir / 'log', [cmd], setup,
                     **NORM_JOB)
    return {'prefix': prefix, 'age_months': float(age_months), 't1_brain': str(t1_brain), 'start_tpl': start_tpl,
            'end_tpl': end_tpl, 'rotation_init': bool(rotation_init), 'script': str(sh),
            'log': str(out_dir / 'log' / f'{prefix}_normalize_4d.out')}


def submit_normalize_4d_array(scans, run_dir, setup='', max_running=50, use_slurm=True, local_parallel=1):
    """normalize_4d of many scans as one Slurm job array (norm4d, NORM_JOB), one task per scan. scans: one dict per
    scan with the arguments of normalize_4d_job_script (t1_brain, age_months; optional out_dir, prefix, start_tpl,
    end_tpl); per scan the job script and log <out_dir>/log/<prefix>_normalize_4d.sh / .out. run_dir: the task list,
    the array script and the Slurm output per task (as submit_direct_normalize_array). Returns {'job_id', 'run_dir',
    'scans': the dicts of normalize_4d_job_script, each with 'task'}. use_slurm: True (default) Slurm jobs (up to max_running runs single jobs, more one job array); False (no Slurm, e.g. a Mac): the job scripts run with bash on this computer, in the background, local_parallel at a time (_submit_array)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scans = [{**normalize_4d_job_script(**s, setup=setup), 'task': i} for i, s in enumerate(scans, 1)]
    job_id = _submit_array([(s['script'], s['log']) for s in scans], run_dir, 'norm4d', NORM_JOB, max_running, use_slurm=use_slurm,
                           local_parallel=local_parallel)
    return {'job_id': job_id, 'run_dir': str(run_dir), 'scans': scans}


PIPELINE_JOB = {'cpus': 8, 'mem': '24G', 'time': '05:00:00'}  # Slurm resources of pipeline (steps 1 and 2)


def pipeline_job_script(t1, age_months, out_dir, t2=None, prefix=None, brain_mask=None, redo_from=None, start_tpl=None,
                        end_tpl=MNI_NAME, keep_inverse=True, setup='', xfm_root=None, n4_region=N4_REGION_DEFAULT,
                        rotation_init=True):
    """Write, without submitting, the Slurm job script of pipeline (steps 1 and 2) of one run: <out_dir>/log/
    <prefix>_pipeline.sh (job <number>_pipe, PIPELINE_JOB; output <prefix>_pipeline.out); it runs `python neonorm.py
    --pipeline <t1> <age_months> <out_dir> --prefix <prefix>` (and --t2, --brain_mask, --redo_from, --start_tpl,
    --end_tpl, --no_inverse, --no_rotation_init). Arguments as pipeline. Returns {'prefix', 'age_months', 't1', 'out_dir',
    'rotation_init', 'script', 'log'}."""
    prefix = prefix or default_prefix(t1)
    out_dir = Path(out_dir)
    _way_4d(age_months, start_tpl, end_tpl, prefix)  # an error here, before the job, if start_tpl is not allowed
    cmd = ['python', Path(__file__).resolve(), '--pipeline', t1, age_months, out_dir, '--prefix', prefix,
           '--n4_region', n4_region] + \
          (['--t2', t2] if t2 else []) + (['--brain_mask', brain_mask] if brain_mask else []) + \
          (['--redo_from', redo_from] if redo_from else []) + (['--start_tpl', start_tpl] if start_tpl else []) + \
          (['--end_tpl', end_tpl] if end_tpl != MNI_NAME else []) + ([] if keep_inverse else ['--no_inverse']) + \
          (['--xfm_root', xfm_root] if xfm_root else []) + ([] if rotation_init else ['--no_rotation_init'])
    sh = _job_script(f"{prefix.replace('sub-', '')}_pipe", f'{prefix}_pipeline', out_dir / 'log', [cmd], setup,
                     **PIPELINE_JOB)
    return {'prefix': prefix, 'age_months': float(age_months), 't1': str(t1), 'out_dir': str(out_dir),
            'rotation_init': bool(rotation_init), 'script': str(sh), 'log': str(out_dir / 'log' / f'{prefix}_pipeline.out')}


def submit_pipeline_array(runs, run_dir, setup='', max_running=50, use_slurm=True, local_parallel=1):
    """pipeline (steps 1 and 2) of many runs as one Slurm job array (pipe, PIPELINE_JOB), one task per run. runs: one
    dict per run with the arguments of pipeline_job_script (t1, age_months, out_dir; optional t2, prefix, brain_mask,
    redo_from, start_tpl, end_tpl); per run the job script and log <out_dir>/log/<prefix>_pipeline.sh / .out. run_dir:
    the task list, the array script and the Slurm output per task. Returns {'job_id', 'run_dir', 'runs': the dicts of
    pipeline_job_script, each with 'task'}. use_slurm: True (default) Slurm jobs (up to max_running runs single jobs, more one job array); False (no Slurm, e.g. a Mac): the job scripts run with bash on this computer, in the background, local_parallel at a time (_submit_array)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    runs = [{**pipeline_job_script(**r, setup=setup), 'task': i} for i, r in enumerate(runs, 1)]
    job_id = _submit_array([(r['script'], r['log']) for r in runs], run_dir, 'pipe', PIPELINE_JOB, max_running, use_slurm=use_slurm,
                           local_parallel=local_parallel)
    return {'job_id': job_id, 'run_dir': str(run_dir), 'runs': runs}


# ---------------------------------------------------------------------------
# Evaluation (notebook 5): the reference cerebellum of each scan (brain input; whole-head input: skull_strip.py)
# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description='neonorm for one scan: steps 1 and 2 with --pipeline, step 1 '
                                            '(preprocessing: orientation, brain mask, N4 + skull stripping) with '
                                            '--preprocess (the default), step 2 (normalisation to MNI by age) with '
                                            '--normalize_4d, or its registration alone with --direct_normalize; the '
                                            'QC: neonorm_eval.py')
    p.add_argument('--check', action='store_true', help='check the software setup and exit')
    p.add_argument('t1', nargs='?', help='step 1 and --pipeline: the T1 as acquired; step 2: <prefix>_T1w_brain_n4.nii.gz of step 1')
    p.add_argument('age_months', nargs='?', type=float, help='age at scan in months')
    p.add_argument('out_dir', nargs='?')
    p.add_argument('--t2', help='step 1: the T2 as acquired (optional); step 2: recorded for the QC (default: the rigid '
                                'T2 of <prefix>_preprocess.json)')
    p.add_argument('--prefix', help='file name prefix (default: the T1 file name without _T1w.nii.gz / '
                                    '_T1w_brain_n4.nii.gz)')
    p.add_argument('--brain_mask', help='step 1: an own brain mask on the T1 as acquired instead of SynthStrip; step 2: '
                                        'recorded for the QC (default: the mask of <prefix>_preprocess.json)')
    p.add_argument('--n4_region', choices=tuple(N4_REGIONS), default=N4_REGION_DEFAULT,
                   help="step 1c: where N4 estimates the bias field: 'brain' (default; SynthStrip and own masks) or 'head' "
                        "(the antsBrainExtraction mask, as the N model)")
    p.add_argument('--redo_from', choices=PREPROCESS_STEPS,
                   help='step 1: make this part and all after it again (default: from the first part whose output is '
                        'missing; see preprocess)')
    p.add_argument('--preprocess', action='store_true',
                   help='step 1: t1 = the T1 as acquired (also the default without --pipeline / --normalize_4d / '
                        '--direct_normalize)')
    p.add_argument('--pipeline', action='store_true',
                   help='steps 1 and 2 one after the other (pipeline): t1 = the T1 as acquired; the options of '
                        'both steps')
    p.add_argument('--direct_normalize', action='store_true',
                   help='step 2 instead of step 1: t1 = <prefix>_T1w_brain_n4.nii.gz of step 1; out_dir optional '
                        '(default: the folder of t1)')
    p.add_argument('--normalize_4d', action='store_true',
                   help='step 2 in one: normalize_4d (registration by age, then to MNI); t1 = '
                        '<prefix>_T1w_brain_n4.nii.gz of step 1; out_dir optional (default: the folder of t1)')
    p.add_argument('--start_tpl', help='with --normalize_4d / --pipeline: the BCP template to start the avgsubj warp from (only '
                                       'below 7.5 months; default: by age)')
    p.add_argument('--end_tpl', default=MNI_NAME, help=f'with --normalize_4d / --pipeline: the end template (default {MNI_NAME})')
    p.add_argument('--no_inverse', action='store_true',
                   help='with --normalize_4d / --pipeline: delete the InverseWarp of the registrations '
                        '(template -> scan; only needed to build the avgsubj template steps)')
    p.add_argument('--xfm_root', help='with --normalize_4d / --pipeline: the template steps (default: <repository>/templates/'
                                      'tpl_xfm_build)')
    p.add_argument('--templates', nargs='+',
                   help='with --direct_normalize: template names (e.g. BCP05M MNI152NLin2009cSym; default: the '
                        'BCP template of the nearest atlas month and MNI); templates registered before are kept')
    p.add_argument('--no_rotation_init', dest='rotation_init', action='store_false',
                   help='with --direct_normalize / --normalize_4d / --pipeline: the centre-of-mass start of antsRegistrationSyN.sh instead of '
                        'the default, a rotation search (antsAI) against the BCP template of the age')
    p.add_argument('--rotation_init', action='store_true', help=argparse.SUPPRESS)  # the default; older job scripts
    p.set_defaults(rotation_init=True)
    p.add_argument('--bcp_templates', help='step 2: UNC BCP 4D atlas folder (sets NEONORM_BCP_TEMPLATES)')
    p.add_argument('--mni_template', help='step 2: templateflow folder tpl-MNI152NLin2009cSym (sets NEONORM_MNI_TEMPLATE)')
    p.add_argument('--synthstrip_models', help='folder with the SynthStrip models (sets NEONORM_SYNTHSTRIP_MODELS)')
    p.add_argument('--threads', type=int, help='CPU threads (sets NEONORM_NTHREADS)')
    p.add_argument('--antspath', help='ANTs bin folder with antsRegistrationSyN.sh (sets ANTSPATH; step 2)')
    a = p.parse_args()
    global SHOW_TOOL_OUTPUT
    SHOW_TOOL_OUTPUT = True  # command line (e.g. a Slurm job): the full output of every tool goes to the log
    if a.antspath:
        os.environ['ANTSPATH'] = a.antspath
    if a.synthstrip_models:
        os.environ['NEONORM_SYNTHSTRIP_MODELS'] = a.synthstrip_models
    if a.threads:
        os.environ['NEONORM_NTHREADS'] = str(a.threads)
    if a.bcp_templates:
        os.environ['NEONORM_BCP_TEMPLATES'] = a.bcp_templates
    if a.mni_template:
        os.environ['NEONORM_MNI_TEMPLATE'] = a.mni_template
    if a.check:
        problems = check_environment(verbose=True)
        print('\nready' if not problems else '\nnot ready:\n  - ' + '\n  - '.join(problems))
        sys.exit(1 if problems else 0)
    if sum(map(bool, (a.preprocess, a.pipeline, a.normalize_4d, a.direct_normalize))) > 1:
        p.error('one of --preprocess, --pipeline, --normalize_4d, --direct_normalize')
    if a.pipeline:
        if not (a.t1 and a.age_months is not None and a.out_dir):
            p.error('--pipeline needs t1 (the T1 as acquired), age_months and out_dir')
        out = _pipeline(a.t1, a.age_months, a.out_dir, t2=a.t2, prefix=a.prefix, brain_mask=a.brain_mask,
                       redo_from=a.redo_from, start_tpl=a.start_tpl, end_tpl=a.end_tpl, xfm_root=a.xfm_root,
                       keep_inverse=not a.no_inverse, n4_region=a.n4_region, rotation_init=a.rotation_init)
        _section('done: --pipeline')
        n = out['normalize_4d']
        print(json.dumps({k: n[k] for k in ('prefix', 'age_months', 'start_tpl', 'end_tpl', 'way', 'path')} |
                         {'metrics': (n['to_mni'] or {}).get('metrics')}, indent=2, default=str))
        return
    if a.normalize_4d:
        if not (a.t1 and a.age_months is not None):
            p.error('--normalize_4d needs t1 (<prefix>_T1w_brain_n4.nii.gz) and age_months')
        out = _normalize_4d(a.t1, a.age_months, a.out_dir, prefix=a.prefix, start_tpl=a.start_tpl, end_tpl=a.end_tpl,
                           xfm_root=a.xfm_root, keep_inverse=not a.no_inverse, rotation_init=a.rotation_init)
        _section('done: --normalize_4d')
        print(json.dumps({k: out[k] for k in ('prefix', 'age_months', 'start_tpl', 'end_tpl', 'way', 'path')} |
                         {'metrics': (out['to_mni'] or {}).get('metrics')}, indent=2, default=str))
        return
    if a.direct_normalize:
        if not (a.t1 and a.age_months is not None):
            p.error('--direct_normalize needs t1 (<prefix>_T1w_brain_n4.nii.gz) and age_months')
        out = direct_normalize(a.t1, a.age_months, a.out_dir, prefix=a.prefix, brain_mask=a.brain_mask, t2=a.t2,
                               templates=a.templates, rotation_init=a.rotation_init)
        _section('done: --direct_normalize')
        print(json.dumps({name: {k: r[k] for k in ('affine', 'warp', 'inverse_warp', 'warped')}
                          for name, r in out.get('normalize', {}).items()}, indent=2, default=str))
        return
    if not (a.t1 and a.age_months is not None and a.out_dir):
        p.error('t1, age_months and out_dir are required (or use --check)')
    out = _preprocess(a.t1, a.age_months, a.out_dir, a.t2, a.prefix, a.brain_mask, redo_from=a.redo_from,
                      n4_region=a.n4_region)
    print(json.dumps({k: out.get(k) for k in ('orient', 'skull_strip', 'head2brain')}, indent=2, default=str))

if __name__ == '__main__':
    main()
