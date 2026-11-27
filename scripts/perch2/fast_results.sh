#!/usr/bin/env bash
# res.sh <egrep pattern of run names>: compact results table
cd /mnt/home/avex
( ulimit -v 2000000; timeout 90 python3 scripts/perch2/fast_exp.py collect 2>&1 | grep -E "^($1)" | awk -F'|' '{ if ($3+0>0) printf "%-18s val %s vpow %s pow %s dart %s | hoP1 %s hoR %s ott %s\n",$1,$3,$17,$4,$18,$14,$13,$16; else printf "%-18s (pending)\n",$1}' )
