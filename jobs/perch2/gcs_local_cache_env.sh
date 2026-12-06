# Source in job scripts: keep every local copy of cloud files (cloudpathlib upload/download cache, avex's
# torch-load cache) on node-local /scratch instead of the NFS home directory, and drop each cached file as
# soon as it is closed. Job scripts remove both directories in their EXIT trap.
export CLOUDPATHLIB_LOCAL_CACHE_DIR=/scratch/$USER/cpcache/${SLURM_JOB_ID:-$$}
export CLOUDPATHLIB_FILE_CACHE_MODE=close_file
export ESP_CACHE_HOME=/scratch/$USER/espcache/${SLURM_JOB_ID:-$$}
mkdir -p "$CLOUDPATHLIB_LOCAL_CACHE_DIR" "$ESP_CACHE_HOME"
# W&B run files (synced to wandb.ai when the run ends) also stay off NFS.
export WANDB_DIR=/scratch/$USER/wandb/${SLURM_JOB_ID:-$$}
mkdir -p "$WANDB_DIR"
