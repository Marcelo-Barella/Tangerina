#!/bin/sh
set -eu

TORCH_VERSION=2.16.0+cpu
WHISPER_VERSION=20250625

pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

constraints="$(mktemp)"
echo "torch==${TORCH_VERSION}" > "${constraints}"

for extra in "$@"; do
  case "${extra}" in
    whisper)
      pip install --no-deps "openai-whisper==${WHISPER_VERSION}"
      pip install -c "${constraints}" more-itertools numba numpy tiktoken tqdm
      ;;
    *)
      pip install -c "${constraints}" -r "${extra}"
      ;;
  esac
done

rm -f "${constraints}"

report="$(pip check || true)"
unmet="$(echo "${report}" | grep -v -e '^No broken requirements found' -e '^openai-whisper .* requires triton[^,]*, which is not installed' || true)"
if [ -n "${unmet}" ]; then
  echo "${unmet}" >&2
  exit 1
fi

torch_dir="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/torch"
rm -rf "${torch_dir}/test" "${torch_dir}/include" "${torch_dir}/share"
find "${torch_dir}/bin" -maxdepth 1 -type f ! -name torch_shm_manager -delete
