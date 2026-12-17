#!/bin/zsh
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
[[ -d node_modules ]] || npm ci || exit 1
npm start -- --open
