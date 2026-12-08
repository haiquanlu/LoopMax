#!/usr/bin/env bash
# Serve a looped transformer with SGLang 0.5.23 and the LoopMax plugin.
#
#   bash scripts/serve_sglang.sh ar      TARGET          [SGLang flags]
#   bash scripts/serve_sglang.sh loopmax TARGET DRAFTER  [SGLang flags]
#
# TARGET is a model directory or Hub ID (ByteDance/Ouro-1.4B, ByteDance/Ouro-2.6B,
# tomg-group-umd/huginn-0125). DRAFTER is a LoopMax drafter: a Hub ID or a folder written by loopmax-export.
# Flags after the positional arguments override the defaults below, for example
#   --max-running-requests 16      serve up to 16 requests at once (default 1)
#   --mem-fraction-static 0.72     Huginn keeps 134 KV planes; give its KV pool more memory
set -euo pipefail
if [[ $# -lt 2 || ($1 != ar && $1 != loopmax) || ($1 == loopmax && $# -lt 3) ]]; then
    sed -n '2,11p' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
mode=$1 target=$2
shift 2
# LoopMax captures its CUDA graphs after SGLang has sized the KV pool, so the pool must leave
# room for them: --mem-fraction-static stays well below SGLang's default.
args=(serve --model-path "$target" --attention-backend fa3 --dtype bfloat16 --page-size 1
      --max-running-requests 1 --context-length 4096 --disable-radix-cache --mem-fraction-static 0.55)
if [[ $mode == loopmax ]]; then
    args+=(--speculative-algorithm LOOPMAX --speculative-draft-model-path "$1")
    shift
fi
exec sglang "${args[@]}" "$@"
