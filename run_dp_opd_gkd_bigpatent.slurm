#!/bin/bash
#
#SBATCH --job-name=dp_bigpatent
#SBATCH --output=logs/dp_bigpatent_%j.out
#SBATCH --error=logs/dp_bigpatent_%j.err
#
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#
#SBATCH --mail-user=fkhadem@scu.edu
#SBATCH --mail-type=END,FAIL

# Go to project directory on WAVE
cd /WAVE/users2/unix/fkhadem/dp_opd

# Use only the venv (do not load Python module — it can pull in an older PyArrow on compute nodes)
source ~/venvs/dpopd_env/bin/activate

# Verify versions (for debugging; remove later if desired)
which python && python -c "import pyarrow; print('pyarrow', pyarrow.__version__)"

# Run the training script
bash run_dp_opd_gkd_bigpatent.sh