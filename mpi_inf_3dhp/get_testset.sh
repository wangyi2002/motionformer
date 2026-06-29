#!/bin/bash
# Script to fetch and unzip the test set
echo "Reading configuration from ./config....." >&2
source ./conf.ig
if [[ $ready_to_download -eq 0 ]]; then
  echo "Please read the documentation and edit the config file accordingly." >&2
  exit 1
fi
source_path="http://gvv.mpi-inf.mpg.de/3dhp-dataset"
dest="$destination/test_data"
if [ ! -f "./mpi_inf_3dhp_test_set.zip" ]; then
  wget "$source_path/mpi_inf_3dhp_test_set.zip"
fi
if [ -f "./mpi_inf_3dhp_test_set.zip" ]; then
  mkdir -p "$dest"
  unzip -o "./mpi_inf_3dhp_test_set.zip" -d "$dest"
  rm "./mpi_inf_3dhp_test_set.zip"
  # Flatten: if zip created a subdirectory, move contents up to test_data/
  subdir=$(ls -d "$dest"/*/ 2>/dev/null | head -1)
  if [ -n "$subdir" ] && [ "$(ls "$dest" | wc -l)" -eq 1 ]; then
    mv "$subdir"* "$dest/" 2>/dev/null
    rmdir "$subdir" 2>/dev/null
  fi
  echo "Test set extracted to $dest"
fi
