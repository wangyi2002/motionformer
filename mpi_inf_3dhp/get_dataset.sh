#!/bin/bash
# Script to fetch the available data (annotations only, no videos).
source ./conf.ig
if [[ $ready_to_download -eq 0 ]]; then
  echo "Please read the documentation and edit the config file accordingly." >&2
  exit 1
fi
source_path="http://gvv.mpi-inf.mpg.de/3dhp-dataset"
train_dir="$destination/train_data"
echo "Download destination: $train_dir" >&2

for subject in ${subjects[@]}; do
  if [ ! -d "$train_dir/S$subject" ]; then
      mkdir -p "$train_dir/S$subject"
  fi
  for seq in 1 2; do
      if [ ! -d "$train_dir/S$subject/Seq$seq" ]; then
          mkdir -p "$train_dir/S$subject/Seq$seq"
      fi
      echo "Downloading Subject $subject, Sequence $seq (annotations only)..." >&2
      wget -nc "$source_path/S$subject/Seq$seq/annot.mat" -O "$train_dir/S$subject/Seq$seq/annot.mat"
      wget -nc "$source_path/S$subject/Seq$seq/camera.calibration" -O "$train_dir/S$subject/Seq$seq/camera.calibration"
  done
done

echo "Done. Downloaded annotations for ${#subjects[@]} subjects." >&2
