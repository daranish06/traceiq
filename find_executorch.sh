#!/usr/bin/env bash
# Print the Python on this laptop that has ExecuTorch's runtime installed (needed for --backend native / inproc).
cd ~
for p in ~/miniconda3/envs/*/bin/python ~/executorch-rpi/*/bin/python ~/executorch-rpi/.??*/bin/python \
         ~/executorch-rpi/executorch/.??*/bin/python ~/*/bin/python ~/.??*/bin/python ~/miniconda3/bin/python; do
  [ -x "$p" ] && "$p" -c "from executorch.extension.pybindings import portable_lib" 2>/dev/null && echo "$p" && exit 0
done
echo "No Python with ExecuTorch found" >&2; exit 1
