#!/bin/zsh
# Judge the 50 human-graded pairs with each judge variant, then compute kappa vs the human grades.
cd "$(dirname "$0")/../.."
for v in "v8 on" "strict off" "strict on"; do
  p=${v% *}; r=${v#* }; out=eval/judge_dev/${p}_${r}; mkdir -p $out
  echo "=== $p reasoning=$r $(date +%T)"
  uv run python scripts/judge.py queries/queries.tsv --pool eval/judge_dev/pool_dev.tsv --out $out --prompt $p --reasoning $r 2>&1 | grep -v Redirects | grep -E "variant|qrels|grades"
  uv run python scripts/kappa.py --qrels $out/qrels.txt --out $out/kappa.json 2>&1 | grep -v Redirects >/dev/null
done
echo "=== done $(date +%T)"
