#! /usr/bin/env bash
#SBATCH --job-name="build_test"
#SBATCH --export=ALL
#SBATCH --mail-user=msbc@astro.princeton.edu
#SBATCH --mail-type=ALL
#SBATCH --ntasks=64
#SBATCH --nodes=1
#SBATCH -t 0:10:00
#SBATCH -A cses

ARGS="-t 0:07:00"
INPUT=athinput.pns_wind
source example_machine.env

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SLURM_OVERLAP=1
export SLURM_GPUS_PER_TASK=0

echo "================= SLURM JOB INFO ================="
echo "Job ID          : $SLURM_JOBID"
echo "Job Name        : $SLURM_JOB_NAME"
echo "User            : $SLURM_JOB_USER"
echo "Partition       : $SLURM_JOB_PARTITION"
echo "Nodes Allocated : $SLURM_JOB_NUM_NODES"
echo "Tasks           : $SLURM_NTASKS"
echo "CPUs per Task   : $SLURM_CPUS_PER_TASK"
echo "Node List       : $SLURM_NODELIST"
echo "--------------------------------------------------"
echo "Expanded Node List:"
scontrol show hostnames $SLURM_NODELIST
echo "--------------------------------------------------"
echo "Running on host : $(hostname)"
echo "Start Time      : $(date)"
echo "=================================================="
echo ""
echo ""

RST=$(ls -rt *.rst ls 2> /dev/null | tail -n 1)

cat <<'EOF'
    _   _   _
   / \ | |_| |__   ___ _ __   __ _   _     _
  / _ \| __| '_ \ / _ \ '_ \ / _` |_| |_ _| |_
 / ___ \ |_| | | |  __/ | | | (_| |_   _|_   _|
/_/   \_\__|_| |_|\___|_| |_|\__,_| |_|   |_|
EOF

if [ -z "$RST" ]; then
  echo "Fresh run"
  ddt --offline --output=output.html srun athena -i $INPUT $ARGS
else
  echo "Restart:" $RST
  ddt --offline --output=output.html srun athena -r $RST $ARGS
fi
