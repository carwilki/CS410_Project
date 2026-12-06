#!/bin/sh
# Keep user state (ratings, HyDE logs, logs) on the cfpb_state volume (/state), separate from the
# replaceable index volume (/data = CFPB_DATA_ROOT): /data/<dir> -> /state/<dir>.
set -e
if [ -d /state ] && [ -w /state ] && [ -w "${CFPB_DATA_ROOT:-/data}" ]; then
  for d in admin hyde_logs logs; do
    mkdir -p "/state/$d"
    ln -sfn "/state/$d" "${CFPB_DATA_ROOT:-/data}/$d"
  done
fi
exec "$@"
