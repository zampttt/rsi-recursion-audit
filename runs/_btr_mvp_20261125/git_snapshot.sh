#!/bin/sh
# 用法: ./git_snapshot.sh "提交说明"
# 先提交 src/（独立仓库，实验分支），再提交本目录，并在说明里记录 src 的提交号。
set -e
cd "$(dirname "$0")"
MSG="${1:?需要提交说明}"
TRAILER="Co-authored-by: factory-droid[bot] <138933559+factory-droid[bot]@users.noreply.github.com>"

if [ -n "$(git -C src status --porcelain)" ]; then
  git -C src add -A
  git -C src commit -q -m "$MSG" -m "$TRAILER"
fi
SRC_HEAD=$(git -C src rev-parse --short HEAD)

git add -A
if git diff --cached --quiet; then
  echo "nothing to commit (src@$SRC_HEAD)"
else
  git commit -q -m "$MSG" -m "src@$SRC_HEAD" -m "$TRAILER"
  git log -1 --format='committed %h: %s'
fi
