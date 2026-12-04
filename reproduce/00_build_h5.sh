#!/usr/bin/env bash
# Rebuild the preprocessed USPTO-50K tensors from the CSV splits.
#
#   bash reproduce/00_build_h5.sh
#
# Reads  data/uspto_50k/uspto50k_{train,val,test}.csv
# Writes data/uspto_50k/unirxnflow_50k_{train,val,test}.h5
#
# build_h5_dataset.py takes no arguments: the paths above are hardcoded relative
# to the script's own directory, and main() builds only the USPTO-50K splits.
# USPTO-MIT has its own function, build_uspto_mit_splits(), which main() does
# NOT call; it expects data/uspto_mit/{train,valid,test}.txt. See
# REPRODUCIBILITY.md for what is and is not covered for MIT.
#
# RDKit version matters here: this step canonicalises and atom-maps molecules,
# so a different RDKit can change which reactions are dropped and therefore the
# .h5 hashes. If your rebuilt files do not match CHECKSUMS.txt, use the released
# .h5 files for an exact reproduction and report the difference.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

cd "$REPO_ROOT"
"$UNIRXNAXIS_PYTHON" build_h5_dataset.py

echo
echo "verifying against CHECKSUMS.txt (h5 lines only)"
if grep -E 'unirxnflow_50k_.*\.h5$' CHECKSUMS.txt | sha256sum -c -; then
  echo "rebuilt .h5 files match the released ones"
else
  echo
  echo "WARNING: rebuilt .h5 files differ from the released ones."
  echo "This is usually an RDKit version difference. Use the released .h5"
  echo "files if you need to match the published numbers exactly."
fi
